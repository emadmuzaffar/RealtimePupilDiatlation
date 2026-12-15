import deeplabcut



# deeplabcut.export_model(
#     cfg_path="./models/PupilLabeler-EmadM-2026-11-28/config.yaml",
#     TFGPUinference=False,
#     make_tar=False
# )


# config_path = deeplabcut.create_pretrained_project(
#     project="PupilLabeler",
#     experimenter="EmadM",
#     videos=["/Users/emadmuzaffar/PycharmProjects/RealtimePupilDiatlation/TestProject/PupilDetector-Emad "
#             "Muzaffar-2026-10-16/videos/output.mp4"],
#     model="mouse_pupil_vclose",
#     working_directory="./models",
#     analyzevideo=False,
#     engine=deeplabcut.Engine.TF
# )

# from dlclive import DLCLive
# import cv2
#
# model = DLCLive(
#     "./models/PupilLabeler-EmadM-2026-11-28/"
#     "exported-models/DLC_PupilLabeler_resnet_50_iteration-0_shuffle-1"
# )
#
# image = cv2.imread("/Users/emadmuzaffar/PycharmProjects/RealtimePupilDiatlation/DLC/pupil-project-Emad-2026-11-06/labeled-data/HFYB00/img000.png")
# image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
#
# prediction = model.init_inference(image)
#
# print(prediction)
# print(prediction.shape)

# import pandas as pd
#
# df = pd.read_csv(
#     "/Users/emadmuzaffar/PycharmProjects/RealtimePupilDiatlation/DLC/pupil-project-Emad-2026-11-06/labeled-data/HFY2/CollectedData_EmadM.csv",
#     header=[0, 1, 2],
#     index_col=[0, 1, 2]
# )
#
# print(df.columns)
# print(df.index)

# import pandas as pd
# from pathlib import Path
#
# df = pd.read_csv("/Users/emadmuzaffar/PycharmProjects/RealtimePupilDiatlation/DLC/pupil-project-Emad-2026-11-06/labeled-data/HFY2/CollectedData_EmadM.csv", header=[0, 1, 2], index_col=0)
#
# df.index = pd.MultiIndex.from_tuples(
#     [Path(path).parts[-3:] for path in df.index]
# )
#
# df.to_csv("/Users/emadmuzaffar/PycharmProjects/RealtimePupilDiatlation/DLC/pupil-project-Emad-2026-11-06/labeled-data/HFY2/CollectedData_EmadM2.csv")

# import pandas as pd
#
# df = pd.read_csv(
#     "/Users/emadmuzaffar/PycharmProjects/RealtimePupilDiatlation/DLC/pupil-project-Emad-2026-11-06/labeled-data/HFY2/CollectedData_EmadM.csv",
#     header=[0, 1, 2],
#     index_col=[0, 1, 2]
# )
#
# df.to_hdf(
#     "/Users/emadmuzaffar/PycharmProjects/RealtimePupilDiatlation/DLC/pupil-project-Emad-2026-11-06/labeled-data/HFY2/CollectedData_EmadM.h5",
#     key="df_with_missing",
#     mode="w"
# )

from pathlib import Path

thing = Path("/Users/emadmuzaffar/PycharmProjects/RealtimePupilDiatlation/DLC/pupil-project-Emad-2026-11-06/labeled-data/HFYB00")

print(thing.name)