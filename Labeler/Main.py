from dlclive import DLCLive
import cv2
from pathlib import Path
import numpy as np
import tensorflow as tf
import pandas as pd
import yaml

modelPath = "./models/PupilLabeler-EmadM-2026-11-28/exported-models/DLC_PupilLabeler_resnet_50_iteration-0_shuffle-1"
configPath = "/Users/emadmuzaffar/PycharmProjects/RealtimePupilDiatlation/Labeler/models/PupilLabeler-EmadM-2026-11-28/config.yaml"

class Model:
    def __init__(self, modelPath, configPath):
        self.model = DLCLive(modelPath)
        self.configPath = configPath
        self.initialized = False

    def labelDir(self, pathstr: str):
        path = Path(pathstr)
        labels = []
        paths = []

        for file in path.iterdir():
            if file.is_file() and file.suffix == ".png":
                label = self._label(path=str(file))
                labels.append(label)
                paths.append(str(file))

        self._package(
            labels=labels,
            paths=paths,
            output=pathstr,
            predictionOutput="./predictions"
        )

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

    # @staticmethod
    # def _verify(self, image, prediction):
    #     points = prediction[:, :2].astype(np.float32)
    #     ellipse = cv2.fitEllipse(points)
    #
    #     cv2.ellipse(image, ellipse, (0, 255, 0), 1)
    #     cv2.imwrite("ellipse.png", image) #fixme

    def _package(self, labels, paths, output: str, predictionOutput: str):
        with open(self.configPath, "r") as file:
            config = yaml.safe_load(file)

        scorer = config["scorer"]
        bodyparts = config["bodyparts"]

        output = Path(output)
        predictionOutput = Path(predictionOutput)
        output.mkdir(parents=True, exist_ok=True)
        predictionOutput.mkdir(parents=True, exist_ok=True)

        labels = np.asarray(labels)
        index = [str(path) for path in paths]

        columns = pd.MultiIndex.from_product(
            [[scorer], bodyparts, ["x", "y"]],
            names=["scorer", "bodyparts", "coords"]
        )

        df = pd.DataFrame(
            labels[:, :, :2].reshape(len(labels), -1),
            index=index,
            columns=columns
        )

        # df.to_csv(output / f"CollectedData_{scorer}.csv")
        #
        # df.to_hdf(
        #     output / f"CollectedData_{scorer}.h5",
        #     key="df_with_missing",
        #     mode="w"
        # )

        predictionColumns = pd.MultiIndex.from_product(
            [[scorer], bodyparts, ["x", "y", "likelihood"]],
            names=["scorer", "bodyparts", "coords"]
        )

        predictionDf = pd.DataFrame(
            labels.reshape(len(labels), -1),
            index=index,
            columns=predictionColumns
        )

        predictionDf.to_csv(predictionOutput / "predictions.csv")

        return df, predictionDf