import numpy as np
from PIL import Image, ImageDraw

from talk_notes.slides import detect_slides

INTERVAL = 2.0


def slide(seed: int) -> Image.Image:
    """A distinct 'slide': random blocks, so different seeds hash far apart."""
    rng = np.random.default_rng(seed)
    blocks = rng.integers(0, 255, (9, 16), dtype=np.uint8)
    return Image.fromarray(blocks).resize((320, 180), Image.NEAREST).convert("RGB")


def with_box(base: Image.Image, i: int) -> Image.Image:
    """`base` plus i extra content boxes, like bullets appearing or code being typed."""
    img = base.copy()
    draw = ImageDraw.Draw(img)
    for k in range(i):
        draw.rectangle([10 + (k % 6) * 50, 10 + (k // 6) * 40, 50 + (k % 6) * 50, 40 + (k // 6) * 40],
                       fill=(255, 255, 255) if k % 2 else (0, 0, 0))
    return img


def run(frames: list[Image.Image], tmp_path, threshold: int = 12, mask=None) -> list[dict]:
    """detect_slides on synthetic frames, one per INTERVAL; slide images are copies of frames."""
    def sample(video, tmp, interval, crop):
        paths = []
        for i, frame in enumerate(frames):
            paths.append(tmp / f"{i:06d}.png")
            frame.save(paths[-1])
        return paths

    def extract(video, t, dest, crop):
        frames[round(t / INTERVAL)].save(dest)

    out = tmp_path / f"slides-{threshold}"
    return detect_slides(tmp_path / "unused.mp4", out, INTERVAL, threshold, 4.0, None, mask,
                         sample_frames=sample, extract_frame=extract)


def test_stable_slides_give_one_image_each(tmp_path):
    slides = run([slide(1)] * 10 + [slide(2)] * 10 + [slide(3)] * 10, tmp_path)
    assert [(s["start"], s["end"]) for s in slides] == [(0, 20), (20, 40), (40, 60)]
    assert all(Image.open(s["image"]).size == (320, 180) for s in slides)


def test_a_short_flash_is_ignored(tmp_path):
    assert len(run([slide(1)] * 10 + [slide(9)] + [slide(1)] * 10, tmp_path)) == 1


def test_small_changes_stay_on_one_slide(tmp_path):
    changed = slide(1)
    ImageDraw.Draw(changed).rectangle([150, 80, 153, 83], fill=(255, 255, 255))  # a 4 px dot: 4 bits
    assert len(run([slide(1)] * 10 + [changed] * 10, tmp_path)) == 1


def test_a_build_keeps_its_final_state(tmp_path):
    base = slide(2)
    frames = [slide(1)] * 8 + [base] * 6 + [with_box(base, 6)] * 6
    slides = run(frames, tmp_path)
    assert len(slides) == 3
    # the saved image of the last slide is the fully built frame (JPEG, so compare approximately)
    saved = np.asarray(Image.open(slides[-1]["image"]), dtype=float)
    assert np.abs(saved - np.asarray(with_box(base, 6), dtype=float)).mean() < 3


def test_continuous_change_gets_a_slide_at_least_every_20_seconds(tmp_path):
    base = slide(4)
    frames = [with_box(base, i // 2) for i in range(60)]  # typing for 120 s
    slides = run(frames, tmp_path)
    gaps = [s["end"] - s["start"] for s in slides]
    assert len(slides) >= 5 and max(gaps) <= 20


def test_higher_threshold_never_gives_more_slides(tmp_path):
    rng = np.random.default_rng(0)
    frames, current, base = [], slide(0), slide(0)
    for i in range(120):  # a mixed talk: new slides, builds, typing, flashes
        r = rng.random()
        if r < 0.05:
            base = slide(int(rng.integers(100, 10_000)))
            current = base
        elif r < 0.3:
            current = with_box(base, int(rng.integers(1, 12)))
        frames.append(slide(99) if rng.random() < 0.03 else current)
    counts = [len(run(frames, tmp_path, t)) for t in (4, 8, 12, 16, 24, 40, 80)]
    assert counts == sorted(counts, reverse=True), counts


def test_empty_video_gives_no_slides(tmp_path):
    assert run([], tmp_path) == []


def test_changes_inside_the_mask_are_ignored(tmp_path):
    rng = np.random.default_rng(5)
    frames = []
    for i in range(30):  # one slide; a "camera" in the bottom-right corner changes every frame
        img = slide(1)
        pose = rng.integers(0, 255, (4, 4, 3), dtype=np.uint8)
        img.paste(Image.fromarray(pose).resize((80, 60), Image.NEAREST), (230, 110))
        frames.append(img)
    assert len(run(frames, tmp_path)) > 1
    assert len(run(frames, tmp_path, mask=[0.68, 0.58, 1.0, 1.0])) == 1
