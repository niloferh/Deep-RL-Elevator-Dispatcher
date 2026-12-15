from configparser import ConfigParser
from datetime import datetime
from pathlib import Path

from metagym.liftsim.environment.animation_scene import LiftSimScene


POLICY_LABELS = {
    "random": "Random",
    "nearest_car": "Nearest Car",
    "collective_control": "Collective Control",
    "DQN": "DQN",
    "PPO": "PPO",
}


def save_simulation_video(traces, config_filename, frame_stride):
    from imageio_ffmpeg import write_frames
    from PIL import Image, ImageDraw, ImageFont

    project_dir = Path(__file__).resolve().parent
    config = ConfigParser()
    config.read(project_dir / "config" / config_filename)
    floors = config.getint("MansionInfo", "NumberOfFloors")
    elevators = config.getint("MansionInfo", "ElevatorNumber")
    timestep = config.getfloat("Configuration", "RunningTimeStep")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output_dir = project_dir / "videos"
    output_dir.mkdir(exist_ok=True)
    video = output_dir / f"simulation_{Path(config_filename).stem}_{timestamp}.mp4"

    scene = LiftSimScene(floors, elevators, config.getfloat("MansionInfo", "FloorHeight"))
    header_height = 34
    width = scene.width * len(POLICY_LABELS)
    height = scene.height + header_height
    height += height % 2
    panel_width = width // len(POLICY_LABELS)
    font = ImageFont.load_default(size=17)

    writer = write_frames(str(video), (width, height), fps=10, codec="libx264", macro_block_size=2)
    writer.send(None)
    try:
        for index in range(max(map(len, traces.values()))):
            frame = Image.new("RGB", (width, height), "#101827")
            draw = ImageDraw.Draw(frame)
            elapsed = index * frame_stride * timestep
            draw.text((14, 8), f"{elevators} elevators  |  Evaluation episode 1  |  Simulation time {elapsed:05.1f} s",
                      font=font, fill="white")
            for column, (agent, label) in enumerate(POLICY_LABELS.items()):
                left = column * panel_width
                if agent in traces:
                    trace = traces[agent]
                    panel = scene.draw(trace[min(index, len(trace) - 1)], title=f"Elevator Simulator · {label}")
                    frame.paste(panel, (left, header_height))
                else:
                    draw.text((left + 14, header_height + 8), f"{label} · Evaluation unavailable",
                              font=font, fill="white")
            writer.send(frame.tobytes())
    finally:
        writer.close()
    print(f"Simulation video saved to: {video}")
