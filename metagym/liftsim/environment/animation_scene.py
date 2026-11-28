"""LiftSim's sprite scene, independent of its window and recording backends."""

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def capture_scene(mansion):
    up, down = mansion.waiting_queue
    return (
        tuple((car.Floor, car.Direction) for car in mansion.state.ElevatorStates),
        tuple(map(len, up)),
        tuple(map(len, down)),
        tuple(mansion.loaded_people),
    )


class LiftSimScene:
    def __init__(self, floors, elevators, floor_height):
        self.floor_spacing = 12.5 * floor_height
        self.width = elevators * 50 + 300
        self.height = int(floors * self.floor_spacing + 90)
        resources = Path(__file__).parent / "animation" / "resources"

        def sprite(name, size):
            with Image.open(resources / f"{name}.png") as source:
                return source.convert("RGBA").resize(size, Image.Resampling.BILINEAR)

        self.background = sprite("background", (self.width, self.height))
        self.line = sprite("line", (self.width, 3))
        self.people = [sprite(str(index), (20, 38)) for index in range(1, 5)]
        self.cars = {
            -1: sprite("down", (35, 45)),
            0: sprite("steady", (35, 50)),
            1: sprite("up", (35, 45)),
        }
        self.header_font = ImageFont.load_default(size=16)
        self.small_font = ImageFont.load_default(size=11)
        self.base = self.background.copy()
        for floor in range(floors):
            self._place(self.base, self.line, self.width // 2, floor * self.floor_spacing + 50)
        draw = ImageDraw.Draw(self.base)
        draw.text((100, 35), "Waiting up", font=self.header_font, anchor="ms", fill="white")
        draw.text((self.width - 100, 35), "Waiting down", font=self.header_font, anchor="ms", fill="white")

    def _place(self, frame, sprite, x, y):
        frame.alpha_composite(sprite, (int(x - sprite.width // 2), int(self.height - y - sprite.height // 2)))

    def draw(self, state, title="Elevator Simulator"):
        cars, up, down, loaded = state
        frame = self.base.copy()
        draw = ImageDraw.Draw(frame)
        draw.text((self.width // 2, 15), title, font=self.header_font, anchor="ms", fill="white")
        for counts, x, direction in ((up, 140, -1), (down, self.width - 140, 1)):
            for floor, count in enumerate(counts):
                y = floor * self.floor_spacing
                if count > 9:
                    self._place(frame, self.people[0], x + direction * (40 if direction == -1 else 15), y + 20)
                    label_x = 130 if direction == -1 else self.width - 95
                    draw.text((label_x, self.height - y - 15), f"x {count}",
                              font=self.small_font, anchor="ms", fill="white")
                else:
                    for index in range(count):
                        self._place(frame, self.people[index % len(self.people)], x + direction * 15 * index, y + 22)
        for index, (floor, direction) in enumerate(cars):
            x = 175 + index * 50
            self._place(frame, self.cars[direction], x, floor * self.floor_spacing - 25)
            draw.text((x, 45), "loading", font=self.small_font, anchor="ms", fill="white")
            draw.text((x, 58), f"{loaded[index]} people", font=self.small_font, anchor="ms", fill="white")
        return frame.convert("RGB")
