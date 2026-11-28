# import deeplabcut
#
# deeplabcut.export_model(
#     cfg_path="/Users/emadmuzaffar/PycharmProjects/RealtimePupilDiatlation/Labeler",
#     TFGPUinference=False,
#     make_tar=False
# )

import deeplabcut

config_path = deeplabcut.create_pretrained_project(
    project="PupilLabeler",
    experimenter="EmadM",
    videos=[],
    model="mouse_pupil_vclose",
    working_directory="./models",
    analyzevideo=False,
    engine=deeplabcut.Engine.TF
)