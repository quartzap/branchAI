"""
Mock ID Card Generator
======================
Generates realistic-looking mock Aadhaar and PAN cards for demo/testing.
These are clearly marked as SPECIMEN/DEMO — not for any real use.

Usage:
    python mock_id_generator.py                     # generates both
    python mock_id_generator.py --type aadhaar       # aadhaar only
    python mock_id_generator.py --type pan            # pan only
"""

import argparse
from pathlib import Path

try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError:
    print("Install Pillow: pip install Pillow")
    exit(1)


def get_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    """Get a font, falling back gracefully."""
    font_paths = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf" if bold else "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
    ]
    for fp in font_paths:
        try:
            return ImageFont.truetype(fp, size)
        except (OSError, IOError):
            continue
    return ImageFont.load_default()


def create_mock_aadhaar(
    name: str = "Rajesh Kumar Sharma",
    dob: str = "15/08/1985",
    gender: str = "Male",
    aadhaar_num: str = "9876 5432 1098",
    address: str = "42, MG Road, Banjara Hills\nHyderabad, Telangana - 500034",
    output_path: str = "mock_aadhaar.png",
):
    """Generate a mock Aadhaar card image."""
    W, H = 1020, 640
    img = Image.new("RGB", (W, H), "#FFFFFF")
    draw = ImageDraw.Draw(img)

    # ── Background ──
    # Top header band (saffron)
    draw.rectangle([0, 0, W, 8], fill="#FF9933")
    # Bottom band (green)
    draw.rectangle([0, H - 8, W, H], fill="#138808")

    # ── Header section ──
    # Emblem placeholder (circle)
    draw.ellipse([40, 25, 100, 85], fill="#1B3A6B", outline="#0D1F3C", width=2)
    draw.text((55, 40), "IN", fill="white", font=get_font(22, bold=True))

    # Title
    draw.text((120, 25), "GOVERNMENT OF INDIA", fill="#333333", font=get_font(16))
    draw.text((120, 48), "भारत सरकार", fill="#333333", font=get_font(16))
    draw.text((120, 72), "UNIQUE IDENTIFICATION AUTHORITY", fill="#1B3A6B", font=get_font(14))

    # Aadhaar logo area
    draw.text((700, 30), "aadhaar", fill="#1B3A6B", font=get_font(36, bold=True))
    draw.text((700, 70), "आधार", fill="#D94A38", font=get_font(20))

    # Separator
    draw.line([30, 100, W - 30, 100], fill="#CCCCCC", width=1)

    # ── Photo placeholder ──
    photo_x, photo_y = 50, 130
    photo_w, photo_h = 200, 240
    draw.rectangle(
        [photo_x, photo_y, photo_x + photo_w, photo_y + photo_h],
        fill="#E8E8E8", outline="#999999", width=2
    )
    # Person silhouette (simple)
    cx, cy = photo_x + photo_w // 2, photo_y + 80
    draw.ellipse([cx - 35, cy - 35, cx + 35, cy + 35], fill="#BBBBBB")  # head
    draw.ellipse([cx - 60, cy + 40, cx + 60, cy + 120], fill="#BBBBBB")  # body

    # ── Details ──
    info_x = 290

    draw.text((info_x, 135), "Name / नाम", fill="#888888", font=get_font(13))
    draw.text((info_x, 155), name, fill="#1A1A1A", font=get_font(22, bold=True))

    draw.text((info_x, 200), "Date of Birth / जन्म तिथि", fill="#888888", font=get_font(13))
    draw.text((info_x, 220), dob, fill="#1A1A1A", font=get_font(20, bold=True))

    draw.text((info_x, 265), "Gender / लिंग", fill="#888888", font=get_font(13))
    draw.text((info_x, 285), gender, fill="#1A1A1A", font=get_font(20, bold=True))

    draw.text((info_x + 250, 265), "SPECIMEN", fill="#FF0000", font=get_font(28, bold=True))

    draw.text((info_x, 330), "Address / पता", fill="#888888", font=get_font(13))
    for i, line in enumerate(address.split("\n")):
        draw.text((info_x, 352 + i * 24), line, fill="#1A1A1A", font=get_font(16))

    # ── Aadhaar Number ──
    draw.rectangle([50, 440, W - 50, 520], fill="#F0F4F8", outline="#1B3A6B", width=2)
    draw.text((80, 455), "Aadhaar No / आधार संख्या", fill="#888888", font=get_font(14))
    draw.text((80, 478), aadhaar_num, fill="#1B3A6B", font=get_font(36, bold=True))

    # ── QR placeholder ──
    qr_x, qr_y, qr_s = W - 180, 440, 80
    draw.rectangle([qr_x, qr_y, qr_x + qr_s, qr_y + qr_s], fill="#1A1A1A")
    # white squares inside
    for r in range(0, qr_s, 10):
        for c in range(0, qr_s, 10):
            if (r // 10 + c // 10) % 3 == 0:
                draw.rectangle(
                    [qr_x + c, qr_y + r, qr_x + c + 8, qr_y + r + 8],
                    fill="#FFFFFF"
                )

    # ── DEMO watermark ──
    watermark_font = get_font(72, bold=True)
    # Semi-transparent by drawing in a light color
    draw.text(
        (250, 250), "DEMO / SPECIMEN",
        fill="#FFD0D0", font=watermark_font
    )

    # ── Footer ──
    draw.text((30, H - 35), "This is a DEMO card for testing purposes only. Not a valid government document.",
              fill="#999999", font=get_font(11))

    img.save(output_path, quality=95)
    print(f"✅ Mock Aadhaar saved: {output_path}  ({W}x{H}px)")
    return output_path


def create_mock_pan(
    name: str = "RAJESH KUMAR SHARMA",
    father_name: str = "MOHAN LAL SHARMA",
    dob: str = "15/08/1985",
    pan_num: str = "ABCPS1234K",
    output_path: str = "mock_pan.png",
):
    """Generate a mock PAN card image."""
    W, H = 860, 540
    img = Image.new("RGB", (W, H), "#FFFFFF")
    draw = ImageDraw.Draw(img)

    # ── Background gradient simulation ──
    for y in range(H):
        r = int(245 - (y / H) * 20)
        g = int(240 - (y / H) * 15)
        b = int(230 - (y / H) * 10)
        draw.line([(0, y), (W, y)], fill=(r, g, b))

    # ── Header ──
    draw.rectangle([0, 0, W, 70], fill="#1B3A6B")
    draw.text((20, 10), "INCOME TAX DEPARTMENT", fill="white", font=get_font(14))
    draw.text((20, 30), "आयकर विभाग", fill="#CCDDFF", font=get_font(14))
    draw.text((20, 50), "GOVT. OF INDIA", fill="#CCDDFF", font=get_font(11))

    draw.text((550, 15), "PERMANENT ACCOUNT NUMBER", fill="white", font=get_font(16, bold=True))
    draw.text((550, 40), "स्थायी खाता संख्या", fill="#CCDDFF", font=get_font(14))

    # ── Photo placeholder ──
    photo_x, photo_y = 600, 100
    photo_w, photo_h = 180, 210
    draw.rectangle(
        [photo_x, photo_y, photo_x + photo_w, photo_y + photo_h],
        fill="#E0E0E0", outline="#888888", width=2
    )
    cx, cy = photo_x + photo_w // 2, photo_y + 70
    draw.ellipse([cx - 30, cy - 30, cx + 30, cy + 30], fill="#AAAAAA")
    draw.ellipse([cx - 50, cy + 35, cx + 50, cy + 100], fill="#AAAAAA")

    # ── PAN Number ──
    draw.text((40, 100), "PAN / स्थायी खाता संख्या", fill="#888888", font=get_font(13))
    draw.text((40, 125), pan_num, fill="#1B3A6B", font=get_font(42, bold=True))

    # ── Details ──
    draw.text((40, 195), "Name / नाम", fill="#888888", font=get_font(13))
    draw.text((40, 218), name, fill="#1A1A1A", font=get_font(22, bold=True))

    draw.text((40, 270), "Father's Name / पिता का नाम", fill="#888888", font=get_font(13))
    draw.text((40, 293), father_name, fill="#1A1A1A", font=get_font(20))

    draw.text((40, 340), "Date of Birth / जन्म तिथि", fill="#888888", font=get_font(13))
    draw.text((40, 363), dob, fill="#1A1A1A", font=get_font(20, bold=True))

    # ── Signature line ──
    draw.line([40, 430, 250, 430], fill="#999999", width=1)
    draw.text((40, 435), "Signature / हस्ताक्षर", fill="#999999", font=get_font(12))

    # ── SPECIMEN watermark ──
    draw.text((180, 200), "SPECIMEN", fill="#FFD0D0", font=get_font(64, bold=True))

    # ── Footer ──
    draw.rectangle([0, H - 40, W, H], fill="#1B3A6B")
    draw.text((20, H - 30), "DEMO CARD — Not a valid government document", fill="#AABBDD", font=get_font(12))

    img.save(output_path, quality=95)
    print(f"✅ Mock PAN saved: {output_path}  ({W}x{H}px)")
    return output_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate mock ID cards for BranchAI demo")
    parser.add_argument("--type", choices=["aadhaar", "pan", "both"], default="both")
    parser.add_argument("--name", default="Rajesh Kumar Sharma")
    parser.add_argument("--output-dir", default=".")
    args = parser.parse_args()

    out = Path(args.output_dir)
    out.mkdir(exist_ok=True)

    if args.type in ("aadhaar", "both"):
        create_mock_aadhaar(name=args.name, output_path=str(out / "mock_aadhaar.png"))

    if args.type in ("pan", "both"):
        create_mock_pan(name=args.name.upper(), output_path=str(out / "mock_pan.png"))

    print("\n🎯 Use these images to test BranchAI's ID verification flow.")
    print("   Upload them in the 'ID Verification' panel of the app.")
