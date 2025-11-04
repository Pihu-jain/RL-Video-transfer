import random
BITRATE_MAP = {
    0: {'bps':200_000, 'psnr':22.0, 'ssim':0.60},
    1: {'bps':500_000, 'psnr':28.0, 'ssim':0.75},
    2: {'bps':1200_000, 'psnr':34.0, 'ssim':0.88},
}
def frame_size_bytes(bitrate_idx, frame_interval=1.0):
    bps = BITRATE_MAP[bitrate_idx]['bps']
    return int(bps * frame_interval / 8.0)
def expected_psnr(bitrate_idx):
    base = BITRATE_MAP[bitrate_idx]['psnr']; return base + random.gauss(0,1.0)
def expected_ssim(bitrate_idx):
    base = BITRATE_MAP[bitrate_idx]['ssim']; return max(0.0, min(1.0, base + random.gauss(0,0.02)))
