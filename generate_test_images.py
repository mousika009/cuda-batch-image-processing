import os
import math

os.makedirs("input_images", exist_ok=True)
width, height = 256, 256

for idx in range(120):
    data = bytearray()
    for y in range(height):
        for x in range(width):
            r = int((x + idx * 3) % 256)
            g = int((y + idx * 5) % 256)
            b = int(128 + 127 * math.sin((x + y + idx * 4) * 0.05))
            data.extend((r, g, b))
    with open(f"input_images/img_{idx:03d}.ppm", "wb") as f:
        f.write(f"P6\n{width} {height}\n255\n".encode())
        f.write(data)

print("Generated 120 PPM test images in input_images/")
