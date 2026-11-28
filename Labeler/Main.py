
# import deeplabcut #fixme
from dlclive import DLCLive
import cv2
from pathlib import Path
import numpy as np
import tensorflow as tf

class Model:
    def __init__(self):
        self.model = DLCLive(
            "./models/PupilLabeler-EmadM-2026-11-28/"
            "exported-models/DLC_PupilLabeler_resnet_50_iteration-0_shuffle-1"
        )
        self.initialized = False

    def labelDir(self, dir):
        dir = Path(dir)
        labels = []
        i: int = 0

        for file in dir.iterdir():
            if file.is_file() and file.suffix == ".png":
                print("image" + str(i))
                label = self._label(path=str(file))
                labels.append(label)
                i = i + 1

        return labels

    def _label(self, path: str):
        image = cv2.imread(path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        if not self.initialized:
            tf.debugging.set_log_device_placement(True)
            prediction = self.model.init_inference(image)
            self.initialized = True
        else:
            prediction = self.model.get_pose(image)
        # todo verify here and then if pass return else like delete and move on
        print(path)
        print(prediction)
        print(prediction.shape)
        return prediction

    def _verify(self, image, prediction):
        #chat
        points = prediction[:, :2].astype(np.float32)
        ellipse = cv2.fitEllipse(points)

        cv2.ellipse(image, ellipse, (0, 255, 0), 1)
        cv2.imwrite("ellipse.png", image) #fixme
        #end chat


class Packager:
    def __init__(self):
        pass


class Main:
    def __init__(self):

        self.model = Model()
        self.packager = Packager()