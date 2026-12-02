# Shared settings for the reproduction scripts. Override any of them in the environment.
#   W      work folder: data/HA-R2R/{train,test,val_unseen}, data/scene_datasets/mp3d, weights/, outputs
#   PY     python of the environment that has habitat-sim + the HA-VLN runtime (see README)
#   PYNAV  python for the navigator server and the rewriter (default: the same as PY)
#   PYPANO extra site folder put first on PYTHONPATH for PYNAV (transformers 5.5 / peft 0.18.1);
#          leave empty when PYNAV is an environment that already has them
#   ENV_SETUP  script that puts the simulator runtime on PYTHONPATH / LD_LIBRARY_PATH (our native
#          layout: havln-work/env.sh); set it to "" where the environment is already set (challenge image)
: "${ENV_SETUP=$HOME/Documents/challenge/havln-work/env.sh}"
if [ -n "$ENV_SETUP" ] && [ -f "$ENV_SETUP" ]; then
  case $- in *u*) _strict=1;; *) _strict=;; esac
  set +u; source "$ENV_SETUP"; [ -n "$_strict" ] && set -u
fi
: "${W:=$HOME/Documents/challenge/havln-work}"
: "${PY:=$W/mm/bin/micromamba run -n hav313 python}"
: "${PYNAV:=$PY}"
: "${PYPANO=$W/py-panovln}"
# challenge runtime config, data root and upstream HA-VLN source (defaults = our native layout;
# inside the challenge image: /app/config/challenge_submission.yaml and /data/havln2)
: "${RUNTIME_CONFIG:=$W/rt/app/config/challenge_submission.yaml}"
: "${DATA_ROOT:=$W/data}"
: "${HAVLN_SRC:=$W/src/HA-VLN}"
HAVLN_SRC_REPO=https://github.com/UWMILab/HA-VLN; HAVLN_SRC_REV=f46f93642d7ab96cc49611f8cfea09cecf2fa7f9
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)

# Pinned public sources (Hugging Face revisions as of the final submission)
HA_REPO=fly1113/HA-VLN;                  HA_REV=c5f1cec167964bda3ba343acc3a18e7aef8540dd
HA_TRAIN_SHA256=568f966edab1fde96891b8c831bf5d1ba83f3658c4d868c8809cc779805cbf19   # HA-R2R/train/train.json.gz
R2R_REPO=Datawhale/VLNCE_data;          R2R_REV=658bee81c49c97c669716e06aa95f3609cc9c10d
R2R_FILE=datasets/R2R_VLNCE_v1-2_preprocessed/train/train.json.gz
R2R_SHA256=f9340166cfaef49885c859f260546a2f81bb4f7d970fd66847fb213178038be1
PAIRS_SHA256=a7c1a080631d4a401a2b786135addd51b3aeb638131fa982b01985b6d4d369c4
QWEN_REPO=Qwen/Qwen2.5-3B-Instruct;     QWEN_REV=aa8e72537993ba99e69dfaafa59ed015b17504d1
PANO_REPO=wangzhen-w/PanoVLN;           PANO_REV=b750c4b797b49e0adb38a0af4cf687410de50688
PANO_SRC=https://github.com/wangzhen-w/PanoVLN; PANO_SRC_REV=6b974ca638999231dc3bf480509a6cc35ed0cf09

QWEN_DIR=$W/weights/qwen2.5-3b-instruct
PANO_DIR=$W/weights/panovln
