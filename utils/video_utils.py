#utils/video_utils.py
import cv2
import subprocess
import os
import imageio_ffmpeg


def read_video(video_path):

    cap = cv2.VideoCapture(video_path)

    frames = []

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        frames.append(frame)

    cap.release()

    return frames


def save_video(
    output_video_frames,
    output_video_path,
    fps=25
):

    if not output_video_frames:
        raise ValueError(
            "No hay frames para guardar."
        )

    height, width = (
        output_video_frames[0].shape[:2]
    )

    fourcc = cv2.VideoWriter_fourcc(
        *"XVID"
    )

    out = cv2.VideoWriter(
        output_video_path,
        fourcc,
        float(fps),
        (
            width,
            height
        )
    )

    for frame in output_video_frames:

        out.write(frame)

    out.release()


def convert_video_for_web(
    input_path,
    output_path
):

    """
    Convierte AVI/XVID a MP4 H.264 compatible con navegador.
    """

    if not os.path.exists(input_path):

        raise FileNotFoundError(
            f"No existe el vídeo: {input_path}"
        )


    ffmpeg = (
        imageio_ffmpeg.get_ffmpeg_exe()
    )


    command = [

        ffmpeg,

        "-y",

        "-i",
        input_path,

        "-c:v",
        "libx264",

        "-preset",
        "medium",

        "-crf",
        "21",

        "-pix_fmt",
        "yuv420p",

        "-movflags",
        "+faststart",

        "-an",

        output_path
    ]


    print(
        f"Convirtiendo para web: "
        f"{output_path}"
    )


    subprocess.run(
        command,
        check=True
    )


    print(
        f"Vídeo web creado: "
        f"{output_path}"
    )