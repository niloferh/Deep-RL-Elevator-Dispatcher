#   Copyright (c) 2018 PaddlePaddle Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from pathlib import Path

import pyglet

from metagym.liftsim.environment.animation_scene import LiftSimScene, capture_scene


class Render(pyglet.window.Window):
    def __init__(self, shared):
        self.shared_mansion = shared
        building = shared.attribute
        self.scene = LiftSimScene(building.NumberOfFloor, building.ElevatorNumber, building.FloorHeight)
        super().__init__(width=self.scene.width, height=self.scene.height)
        self.frame = []
        self.image_count = 0
        self.gif_count = 0
        Path("image_buffer").mkdir(exist_ok=True)
        Path("animation_buffer").mkdir(exist_ok=True)

    def view(self):
        self.dispatch_events()
        self.switch_to()
        self.clear()
        frame = self.scene.draw(capture_scene(self.shared_mansion))
        image = pyglet.image.ImageData(frame.width, frame.height, "RGB", frame.tobytes(), pitch=-frame.width * 3)
        image.blit(0, 0)
        self.flip()

        frame.save(f"image_buffer/image{self.image_count}.png")
        self.frame.append(frame)
        self.image_count += 1
        if self.image_count == 1000:
            self.frame[0].save(
                f"animation_buffer/animation{self.gif_count}.gif",
                append_images=self.frame[1:], save_all=True, duration=10, loop=0,
            )
            self.frame = []
            self.image_count = 0
            self.gif_count += 1
