"""Draws icon.ico (rounded square, blue to purple, white sound wave) for the monitor and its shortcut."""
from PIL import Image, ImageDraw

S = 256
img = Image.new("RGBA", (S, S))
grad = Image.new("RGBA", (S, S))
d = ImageDraw.Draw(grad)
a, b = (0x5b, 0x8c, 0xff), (0x8f, 0x6b, 0xff)
for y in range(S):
    t = y / (S - 1)
    d.line([(0, y), (S, y)], fill=tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(3)) + (255,))
mask = Image.new("L", (S, S))
ImageDraw.Draw(mask).rounded_rectangle([8, 8, S - 8, S - 8], radius=56, fill=255)
img.paste(grad, (0, 0), mask)

d = ImageDraw.Draw(img)
heights = [40, 84, 132, 168, 112, 150, 92, 56]
w, gap = 16, 10
x = (S - (len(heights) * w + (len(heights) - 1) * gap)) // 2
for h in heights:
    d.rounded_rectangle([x, S // 2 - h // 2, x + w, S // 2 + h // 2], radius=w // 2, fill="white")
    x += w + gap

img.save("icon.ico", sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
img.save("icon.png")
