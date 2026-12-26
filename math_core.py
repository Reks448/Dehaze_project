"""
Core dehazing maths (Dark Channel Prior + optional DehazeNet transmission).

Model of haze:      I(x) = J(x) * t(x) + A * (1 - t(x))
Recovered image:    J(x) = (I(x) - A) / t(x) + A

Everything here works on float images in the range 0..1 internally; the public
function `recover_image` takes and returns ordinary uint8 RGB arrays.
"""
import cv2
import numpy as np

# ---------------------------------------------------------------- tuning knobs
T_MIN = 0.25          # lower bound for transmission (old code used 0.10 -> 10x noise gain)
GF_EPS = 1e-3         # guided-filter regularisation for the transmission map
DENOISE_STRENGTH = 0.8  # max blend of the smoothed result, used only where t is low
TARGET_BRIGHTNESS = 0.40  # dark results are lifted toward this mean brightness (set 0 to disable)
GAMMA_MIN = 0.75          # ...but never by more than this gamma, so dark scenes stay dark


# ---------------------------------------------------------------- filters
def _box(x, r):
    # (2r+1) x (2r+1) normalised box filter. (The old code passed (r, r), an even-sized
    # window that is not centred on the pixel and shifts the transmission map.)
    return cv2.boxFilter(x, -1, (2 * r + 1, 2 * r + 1), normalize=True,
                         borderType=cv2.BORDER_REFLECT)


def guided_filter(I, p, r, eps):
    """Edge-preserving smoothing of `p` using guide image `I` (both float32, 2-D)."""
    mean_I, mean_p = _box(I, r), _box(p, r)
    cov_Ip = _box(I * p, r) - mean_I * mean_p
    var_I = _box(I * I, r) - mean_I * mean_I
    a = cov_Ip / (var_I + eps)
    b = mean_p - a * mean_I
    return _box(a, r) * I + _box(b, r)


# ---------------------------------------------------------------- DCP pieces
def get_dark_channel(img, patch_size=15):
    """Per-pixel minimum over colour channels, then minimum over a patch."""
    min_img = np.min(img, axis=2)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (patch_size, patch_size))
    return cv2.erode(min_img, kernel)


def estimate_atmospheric_light(img, dark):
    """Colour of the haze/sky: average of the brighter half of the haziest 0.1 % pixels."""
    h, w = dark.shape
    n = max(int(h * w * 0.001), 1)
    idx = np.argpartition(dark.reshape(-1), -n)[-n:]
    cand = img.reshape(-1, 3)[idx]
    brightness = cand.sum(axis=1)
    cand = cand[brightness >= np.median(brightness)]
    return np.clip(cand.mean(axis=0), 0.05, 1.0).astype(np.float32)


def _patch_size(h, w):
    # scale the patch with the image instead of always using 15 px
    return int(np.clip(round(min(h, w) / 40), 7, 21)) | 1


def _gf_radius(patch, h, w):
    return int(max(1, min(4 * patch, min(h, w) // 2 - 1)))


def dcp_transmission(img, gray, A, omega, patch):
    raw = 1.0 - omega * get_dark_channel(img / A, patch)
    h, w = gray.shape
    return guided_filter(gray, raw.astype(np.float32), _gf_radius(patch, h, w), GF_EPS)


# ---------------------------------------------------------------- DehazeNet
def predict_transmission_ai(img_rgb_uint8, model, max_side=1024):
    """
    Run DehazeNet over the whole image and return a transmission map (H, W) in 0..1.

    IMPORTANT: this checkpoint was trained on raw 0..255 pixel values, NOT 0..1.
    (Feeding 0..1 makes the network output a flat ~0.50 map regardless of the image.)

    The network looks at 16x16 patches and shrinks the image by 15 px (5-1 + 7-1 + 6-1),
    so we pad by 7/8 px first to get one transmission value per pixel.
    """
    import torch
    import torch.nn.functional as F

    h, w = img_rgb_uint8.shape[:2]
    work = img_rgb_uint8
    scale = max(h, w) / float(max_side)
    if scale > 1.0:  # big photo: infer on a smaller copy (t is smooth) to save time/RAM
        work = cv2.resize(img_rgb_uint8, (int(round(w / scale)), int(round(h / scale))),
                          interpolation=cv2.INTER_AREA)

    x = torch.from_numpy(np.ascontiguousarray(work.transpose(2, 0, 1))).float().unsqueeze(0)  # 0..255
    x = F.pad(x, (7, 8, 7, 8), mode="replicate")
    with torch.no_grad():
        t = model(x)[0, 0].cpu().numpy().astype(np.float32)

    if t.shape != (h, w):
        t = cv2.resize(t, (w, h), interpolation=cv2.INTER_LINEAR)
    return t


def calibrate_to_reference(t_net, t_ref):
    """
    The shipped checkpoint gets the *structure* of the scene right (it correlates ~0.98 with the
    dark-channel estimate) but squeezes the values into a narrow band (~0.17-0.34), so nearby
    objects look 'hazy' and get over-corrected into black. Keep the network's structure and
    take mean / spread from the dark-channel estimate.
    """
    z = (t_net - t_net.mean()) / (t_net.std() + 1e-6)
    return np.clip(t_ref.mean() + z * t_ref.std(), 0.05, 1.0).astype(np.float32)


# ---------------------------------------------------------------- main entry point
def recover_image(img_array, engine, omega=0.95, model=None):
    """
    img_array : uint8 RGB image (H, W, 3)
    engine    : "Advanced Baseline (Guided DCP)" or "AI Deep Learning (DehazeNet)"
    omega     : dehazing strength 0..1 (how much haze to remove)
    returns   : uint8 RGB dehazed image
    """
    img_array = np.ascontiguousarray(img_array)
    img = img_array.astype(np.float32) / 255.0
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0

    patch = _patch_size(h, w)
    dark = get_dark_channel(img, patch)
    A = estimate_atmospheric_light(img, dark)

    use_ai = "AI" in str(engine) and model is not None
    if use_ai:
        t_net = predict_transmission_ai(img_array, model)
        if float(np.std(t_net)) < 1e-3:
            # degenerate network output (e.g. weights not loaded) -> fall back to pure DCP
            t = dcp_transmission(img, gray, A, 0.9, patch)
        else:
            t_ref = dcp_transmission(img, gray, A, 0.9, patch)
            t = guided_filter(gray, calibrate_to_reference(t_net, t_ref),
                              _gf_radius(patch, h, w), GF_EPS)
    else:
        t = dcp_transmission(img, gray, A, omega, patch)

    t = np.clip(t, T_MIN, 1.0)
    J = np.clip((img - A) / t[..., None] + A, 0.0, 1.0)

    # Noise control: dividing by a small t multiplies sensor / JPEG noise. Smooth the result
    # with an edge-preserving filter, but only where t is low (far / hazy areas).
    J_smooth = np.dstack([guided_filter(gray, np.ascontiguousarray(J[..., c]), 5, 2e-3)
                          for c in range(3)])
    wgt = DENOISE_STRENGTH * np.clip((0.55 - t) / 0.35, 0.0, 1.0)[..., None]
    J = np.clip(J * (1 - wgt) + J_smooth * wgt, 0.0, 1.0)

    # Dark-channel dehazing always darkens the picture; lift it back (never brighter than the input).
    target = min(TARGET_BRIGHTNESS, float(img.mean()))
    mean_J = float(J.mean())
    if target > 0 and 1e-3 < mean_J < target:
        gamma = np.clip(np.log(target) / np.log(mean_J), GAMMA_MIN, 1.0)
        J = J ** gamma

    # (The old extra "unsharp mask" with weights 1.5 / -0.5 was removed: it amplified noise
    #  and created the blocky colour patches.)
    return (J * 255.0 + 0.5).astype(np.uint8)
