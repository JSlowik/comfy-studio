"""Read ComfyStudio's shared catalog. No global active stack or model downloads."""
import hashlib
import json
from pathlib import Path


CATALOG = Path(__file__).resolve().parents[2] / 'lora-catalog.json'
LORA_DIR = 'Minimax/ComfyUI/models/loras/'
LOADER = 'LoraLoaderModelOnly'
IMAGE = 'MiniMax H3 Image'
VIDEO = 'MiniMax H3 Video'
WORKFLOWS = {'make_still': IMAGE, 'edit_picture': IMAGE, 'render_shot': VIDEO}
SAMPLERS = ['euler_ancestral', 'euler', 'lcm', 'dpmpp_2m']
SCHEDULERS = ['simple', 'normal', 'karras', 'sgm_uniform']
STACK = {'type': 'array', 'description': 'Ordered catalog LoRAs for this call only; use lora_catalog for IDs or aliases.',
         'maxItems': 8, 'items': {'type': 'object', 'additionalProperties': False, 'required': ['id'],
         'properties': {'id': {'type': 'string'}, 'preset': {'type': 'string'},
                        'strength': {'type': 'number', 'minimum': -2, 'maximum': 2}}}}
SAMPLING = {'type': 'object', 'description': 'Image stack only: recommended=true opts into publisher sampling; explicit values win.',
            'additionalProperties': False, 'properties': {
                'recommended': {'type': 'boolean'}, 'sampler': {'type': 'string', 'enum': SAMPLERS},
                'scheduler': {'type': 'string', 'enum': SCHEDULERS}, 'steps': {'type': 'integer', 'minimum': 1, 'maximum': 50},
                'cfg': {'type': 'number', 'minimum': 0, 'maximum': 15}}}


class CatalogError(ValueError):
    pass


def _require(ok, message):
    if not ok:
        raise CatalogError(message)


def _names(values):
    _require(isinstance(values, list) and all(isinstance(x, str) and x.strip() for x in values),
             'Expected a list of nonempty catalog names.')
    return [x.strip().casefold() for x in values]


def _read():
    try:
        data = json.loads(CATALOG.read_text(encoding='utf-8-sig'))
    except (OSError, ValueError, RecursionError) as e:
        raise CatalogError('Cannot read lora-catalog.json: ' + type(e).__name__) from e
    _require(isinstance(data, dict) and type(data.get('schema_version')) is int and data['schema_version'] == 1
             and isinstance(data.get('entries'), list), 'Expected LoRA catalog schema_version 1 with an entries list.')
    index = {}
    for item in data['entries']:
        _require(isinstance(item, dict), 'Malformed catalog entry.')
        for key in ('file', 'local_validation', 'source', 'compatibility', 'publisher_settings', 'local_presets'):
            _require(isinstance(item.get(key, {}), dict), f'Invalid {key} in LoRA catalog.')
        for name in _names([item.get('id')]) + _names(item.get('aliases', [])):
            _require(name not in index, 'Duplicate or ambiguous LoRA ID/alias: ' + name)
            index[name] = item
    return data['entries'], index


def _find(index, key):
    name = _names([key])[0]
    _require(name in index, 'Unknown LoRA ID or alias; use lora_catalog to list installed versions.')
    return index[name]


def _verify(item, *, inspect_only=False):
    info = item.get('file', {})
    _require(info.get('sandbox') == 'Minimax' and info.get('format') == 'safetensors',
             'Only MiniMax sandbox safetensors are supported.')
    selector, relative = info.get('comfyui_selector'), info.get('relative_path')
    _require(isinstance(selector, str) and isinstance(relative, str), 'Missing LoRA path or selector.')
    selector = selector.replace('\\', '/')
    _require(selector.lower().endswith('.safetensors') and ':' not in selector and '\x00' not in selector
             and all(part and not part.endswith(('.', ' ')) for part in selector.split('/'))
             and relative.replace('\\', '/') == LORA_DIR + selector, 'Unsafe or mismatched LoRA selector.')
    try:
        root = CATALOG.parent.resolve() / LORA_DIR
        try:
            path = (root / selector).resolve(strict=True)
        except FileNotFoundError:
            # Diagnose the old flat layout only. Never switch selectors at render time.
            if not inspect_only or '/' in selector or item.get('base_model') not in (IMAGE, VIDEO):
                raise
            folder = 'image' if item['base_model'] == IMAGE else 'video'
            selector = folder + '/' + selector
            path = (root / selector).resolve(strict=True)
        _require(path.is_relative_to(root) and path.is_file(), 'LoRA outside the MiniMax model directory.')
        size = info.get('size_bytes')
        _require(type(size) is int and size > 0 and path.stat().st_size == size, 'LoRA size mismatch.')
        digest = hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b''):
                digest.update(block)
    except (OSError, RuntimeError) as e:
        raise CatalogError('Missing or unreadable LoRA file: ' + item['id']) from e
    _require(digest.hexdigest() == str(info.get('sha256')).lower(), 'LoRA SHA-256 mismatch: ' + item['id'])
    return {'selector': selector, 'size_bytes': size, 'sha256': digest.hexdigest()}


def _blocked(item):
    validation = item.get('local_validation', {})
    if validation.get('mm_studio_enabled') is not True:
        return 'disabled in the catalog'
    if item.get('type') != 'LoRA' or item.get('base_model') not in WORKFLOWS.values():
        return 'not an H3 image or video LoRA'
    if validation.get('publisher_sha256_matched') is False or validation.get('comfyui_loader_verified', LOADER) != LOADER:
        return 'incompatible loader or failed publisher validation'
    return None


def lora_catalog(key=None):
    """Listing is metadata-only; a single lookup verifies the file even when disabled."""
    try:
        entries, index = _read()
        rows = []
        for item in (entries if key is None else [_find(index, key)]):
            row = {k: item[k] for k in ('id', 'title', 'base_model', 'aliases', 'last_checked') if k in item}
            row['blocked'] = _blocked(item)
            if key is not None:
                verified = _verify(item, inspect_only=True)
                row['verified_file'] = verified
                if verified['selector'] != item['file']['comfyui_selector'].replace('\\', '/'):
                    row['path_warning'] = 'Catalog selector is stale. Found a matching file in a subfolder; inspection only.'
                    row['blocked'] = row['blocked'] or 'stale catalog selector'
                row['render_tested'] = item.get('local_validation', {}).get('render_tested') is True
                if not row['blocked']:
                    row.update({k: item.get(k, {}) for k in ('publisher_settings', 'local_presets', 'compatibility')})
            rows.append(row)
        return {'ok': True, 'entries': rows}
    except CatalogError as e:
        return {'ok': False, 'error': str(e)}


def _sampling(options, sources):
    rules = SAMPLING['properties']
    _require(isinstance(options, dict) and options.keys() <= rules.keys()
             and type(options.get('recommended', False)) is bool, 'Invalid lora_sampling options.')
    resolved = {}
    for key, rule in rules.items():
        if key == 'recommended':
            continue
        choices = [s[key] for s in sources if key in s]
        if key in options:
            value = options[key]
        elif choices:
            value = choices[0]
            _require(all(v == value for v in choices), f'Conflicting {key} recommendations; specify lora_sampling.{key}.')
        else:
            continue
        if 'enum' in rule:
            _require(isinstance(value, str), f'Invalid {key}.')
            value = value.strip().lower().replace(' ', '_')
            _require(value in rule['enum'], f'Unsupported {key}; choose from {rule["enum"]}.')
        else:
            types = (int,) if rule['type'] == 'integer' else (int, float)
            _require(type(value) in types and rule['minimum'] <= value <= rule['maximum'], f'Invalid {key}.')
        resolved[key] = value
    return resolved


def resolve(workflow, loras, sampling=None):
    """Take a fresh snapshot. A null/empty stack takes the unchanged legacy path."""
    _require(isinstance(workflow, str) and workflow in WORKFLOWS, 'Unknown LoRA workflow.')
    if loras is None or loras == []:
        _require(sampling is None, 'lora_sampling requires a LoRA stack.')
        return None
    _require(isinstance(loras, list) and len(loras) <= STACK['maxItems'], 'Expected up to eight LoRA requests.')
    _require(sampling is None or (WORKFLOWS[workflow] == IMAGE and isinstance(sampling, dict)),
             'lora_sampling is an image-only object; video retains the shot recipe.')
    _, index = _read()
    stack, sources, warnings = [], [], []
    chosen, incompatible, hashes, selectors = set(), set(), set(), set()
    for request in loras:
        _require(isinstance(request, dict) and request.keys() <= STACK['items']['properties'].keys(),
                 'LoRA requests accept only id, preset and strength.')
        item = _find(index, request.get('id'))
        key = item['id']
        reason = _blocked(item)
        _require(not reason, f'{key}: {reason}')
        compat = item.get('compatibility', {})
        _require(item['base_model'] == WORKFLOWS[workflow] and workflow in _names(compat.get('workflows', list(WORKFLOWS))),
                 f'{key} is not compatible with {workflow}.')
        names = set(_names([key]) + _names(item.get('aliases', [])))
        _require(not names & chosen, 'Duplicate LoRA: ' + key)
        chosen.update(names)
        incompatible.update(_names(compat.get('conflicts', [])))
        _require(not incompatible & chosen, 'The catalog marks these LoRAs as conflicting.')
        publisher = item.get('publisher_settings', {})
        preset = {}
        if 'preset' in request:
            name = request['preset']
            presets = item.get('local_presets', {})
            _require(isinstance(name, str) and name in presets and isinstance(presets[name], dict), 'Unknown preset for ' + key)
            preset = presets[name]
            _require(preset.keys() <= {'strength', 'sampler', 'scheduler', 'steps', 'cfg'}, 'Unsupported preset fields.')
        bounds = publisher.get('model_strength', {})
        _require(isinstance(bounds, dict), 'Invalid publisher strength settings.')
        strength = request.get('strength', preset.get('strength', bounds.get('start')))
        _require(type(strength) in (int, float) and -2 <= strength <= 2, 'Supply a finite strength from -2 to 2 for ' + key)
        lo, hi = bounds.get('min', -2), bounds.get('max', 2)
        _require(type(lo) in (float, int) and type(hi) in (float, int) and lo <= hi, 'Invalid publisher strength range.')
        if not lo <= strength <= hi:
            warnings.append(f'{key}: strength outside publisher recommendations.')
        if WORKFLOWS[workflow] == IMAGE:
            sources.append({**(publisher if (sampling or {}).get('recommended') else {}), **preset})
        else:
            _require(preset.keys() <= {'strength'}, 'Video presets support strength only.')
        verified = _verify(item)
        selector = verified['selector'].casefold()
        _require(verified['sha256'] not in hashes and selector not in selectors, 'Duplicate LoRA file in stack.')
        hashes.add(verified['sha256'])
        selectors.add(selector)
        stack.append({'id': key, 'strength': strength, **verified,
                      **({'preset': request['preset']} if 'preset' in request else {})})
    return {'workflow': workflow, 'stack': stack, 'sampling': _sampling(sampling or {}, sources), 'warnings': warnings}


def match_server(plan, choices):
    """Use exact ComfyUI spelling (including Windows separators), not basename matching."""
    for entry in plan['stack']:
        hits = [x for x in choices if isinstance(x, str) and x.replace('\\', '/') == entry['selector']]
        _require(len(hits) == 1, 'LoRA not uniquely listed by ComfyUI: ' + entry['id'])
        entry['selector'] = hits[0]


def apply(api, plan):
    """Splice one ordered chain before the model fans out in a fresh, already fitted graph."""
    if not plan:
        return
    roots = [key for key, node in api.items() if node['class_type'] == 'UNETLoader']
    _require(len(roots) == 1, 'Expected a single H3 diffusion model.')
    link = [roots[0], 0]
    targets = [(node['inputs'], k) for node in api.values() for k, v in node['inputs'].items() if v == link]
    _require(targets, 'No H3 model consumers found.')
    existing = {str(n['inputs'].get('lora_name', '')).replace('\\', '/').casefold() for n in api.values()}
    # Still / edit paths add image references in the low numbered slots after this call.
    next_id = max([10000] + [int(k) for k in api if k.isdecimal()]) + 1
    nodes = {}
    for entry in plan['stack']:
        _require(entry['selector'].replace('\\', '/').casefold() not in existing, 'LoRA already in the Studio recipe.')
        nodes[str(next_id)] = {'class_type': LOADER, 'inputs': {'model': link, 'lora_name': entry['selector'],
                                                               'strength_model': entry['strength']}}
        link = [str(next_id), 0]
        next_id += 1
    settings = plan['sampling']
    if settings:
        # These IDs belong to h3r_location360._h3i_api only. Never change the video recipe.
        _require(WORKFLOWS[plan['workflow']] == IMAGE and
                 all(api.get(k, {}).get('class_type') == cls for k, cls in
                     [('7', 'CFGGuider'), ('8', 'SamplerEulerAncestral'), ('9', 'BasicScheduler')]),
                 'Unexpected H3 image sampler layout.')
        if 'sampler' in settings and settings['sampler'] != 'euler_ancestral':
            api['8'] = {'class_type': 'KSamplerSelect', 'inputs': {'sampler_name': settings['sampler']}}
        if 'cfg' in settings:
            api['7']['inputs']['cfg'] = settings['cfg']
        api['9']['inputs'].update({k: settings[k] for k in ('scheduler', 'steps') if k in settings})
    api.update(nodes)
    for inputs, key in targets:
        inputs[key] = list(link)
