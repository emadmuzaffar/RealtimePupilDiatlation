
import deeplabcut
from dlclive import DLCLive
import cv2
from pathlib import Path

class Model:
    def __init__(self):
        self.model = DLCLive(
            "./models/PupilLabeler-EmadM-2026-11-28/"
            "exported-models/DLC_PupilLabeler_resnet_50_iteration-0_shuffle-1"
        )

    def labelDir(self, dir):
        dir = Path(dir)
        labels = []

        for file in dir.iterdir():
            if file.is_file() and file.suffix == ".jpg":
                label = self.label(path=str(file))
                labels.append(label)

        return labels

    def label(self, path: str):
        image = cv2.imread(path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        prediction = self.model.init_inference(image)
        return prediction

class Packager:
    def __init__(self):
        pass

class Verifier:
    def __init__(self):
        pass

class Main:
    def __init__(self):
        self.model = Model()
        self.verifier = Verifier()
        self.packager = Packager()