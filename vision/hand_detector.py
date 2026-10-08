import mediapipe as mp


class HandDetector:

    def __init__(self, model_path):

        self.latest_result = None

        BaseOptions = mp.tasks.BaseOptions

        HandLandmarker = (
            mp.tasks.vision.HandLandmarker
        )

        HandLandmarkerOptions = (
            mp.tasks.vision.HandLandmarkerOptions
        )

        VisionRunningMode = (
            mp.tasks.vision.RunningMode
        )

        def on_result(
            result,
            output_image,
            timestamp_ms
        ):
            self.latest_result = result

        self.options = HandLandmarkerOptions(

            base_options=BaseOptions(
                model_asset_path=model_path
            ),

            running_mode=(
                VisionRunningMode.LIVE_STREAM
            ),

            num_hands=2,

            result_callback=on_result
        )

        self.landmarker = (
            HandLandmarker.create_from_options(
                self.options
            )
        )

    def process(self, mp_image, timestamp):

        self.landmarker.detect_async(
            mp_image,
            timestamp
        )

        return self.latest_result

    def close(self):

        self.landmarker.close()