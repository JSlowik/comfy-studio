"""Conservative flat four-point registration for H3 edits, on the final canvas."""
from PIL import Image


def align_edit(source, edit):
    """Return a same-size PIL image and a serializable decision. Never write to source."""
    def skip(reason):
        return edit, {"applied": False, "reason": reason}

    try:
        import cv2 as cv
        import numpy as np
    except (ImportError, OSError) as exc:
        return skip(f"alignment dependencies unavailable: {exc}")

    w, h = edit.size
    if w * h > 32 * 1024**2 or max(w, h) >= 32767:
        return skip("canvas too large for alignment")
    # Match PixelDriftFix's downscale=4. Scale the reference, never the output.
    small = tuple(max(64, (n + 3) // 4) for n in (w, h))

    def gray(pixels):
        reduced = cv.resize(pixels, small, interpolation=cv.INTER_AREA)
        return cv.cvtColor(reduced, cv.COLOR_RGB2GRAY)

    try:
        with Image.open(source) as original:
            ref = gray(np.asarray(original.convert('RGB').resize(edit.size, Image.Resampling.LANCZOS)))
        pixels = np.asarray(edit)
        moving = gray(pixels)
        sift = cv.SIFT_create(nfeatures=4096, contrastThreshold=0.01, edgeThreshold=20)
        a, da = sift.detectAndCompute(moving, None)
        b, db = sift.detectAndCompute(ref, None)
        if da is None or db is None or min(len(a), len(b)) < 8:
            return skip("too few features")
        pairs = cv.BFMatcher(cv.NORM_L2).knnMatch(da, db, k=2)
        matches = [p for p, q in pairs if p.distance < 0.8 * q.distance]
        if len(matches) < 8:
            return skip("too few unambiguous matches")
        start = np.float32([a[p.queryIdx].pt for p in matches])
        end = np.float32([b[p.trainIdx].pt for p in matches])
        transform, mask = cv.findHomography(start, end, cv.RANSAC, 2.0)
        if transform is None or mask is None or not np.isfinite(transform).all():
            return skip("no stable transform")
        keep = mask.ravel().astype(bool)
        start, end = start[keep], end[keep]
        if len(start) < 8 or cv.contourArea(cv.convexHull(start)) < 0.02 * ref.size:
            return skip("insufficient distributed matches")

        # ECC estimates reference -> edit, the reverse of the final warp.
        score, inverse = cv.findTransformECC(
            ref, moving, np.linalg.inv(transform).astype(np.float32), cv.MOTION_HOMOGRAPHY,
            (cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_COUNT, 50, 1e-6), None, 5)
        if not np.isfinite(score) or score <= 0.3:
            return skip("weak alignment correlation")
        refined = np.linalg.inv(inverse.astype(np.float64))
        scale = np.diag([small[0] / w, small[1] / h, 1.0])
        full = (np.linalg.inv(scale) @ refined @ scale).astype(np.float32)
        corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        depths = corners @ full[2, :2] + full[2, 2]
        if not np.isfinite(full).all() or np.any(depths <= 1e-6):
            return skip("invalid perspective")
        moved = cv.perspectiveTransform(corners[:, None, :], full)[:, 0]
        shift = float(np.linalg.norm(moved - corners, axis=1).max())
        if not np.isfinite(shift) or shift > 0.02 * min(w, h):
            return skip("excessive corner shift")
        if shift < 0.1:
            return skip("already aligned")
        projected = cv.perspectiveTransform(start[:, None, :], refined)[:, 0]
        before = np.median(np.linalg.norm(start - end, axis=1))
        after = np.median(np.linalg.norm(projected - end, axis=1))
        if not after < before:
            return skip("no improvement in matched features")
        aligned = cv.warpPerspective(pixels, full, edit.size, flags=cv.INTER_LINEAR,
                                     borderMode=cv.BORDER_REPLICATE)
        return Image.fromarray(aligned), {"applied": True, "inliers": len(start),
                                          "max_shift_px": round(shift, 2)}
    except (cv.error, np.linalg.LinAlgError, OSError, ValueError, AttributeError) as exc:
        return skip(f"alignment failed: {type(exc).__name__}: {str(exc)[:180]}")
