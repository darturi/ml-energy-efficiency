if [ "${BASH_SOURCE[0]}" -ef "$0" ]; then
    echo "This is a config file, source it."
    exit 1
fi
export PYTHONPATH=/home/slurm/comp597/students/daarao/site-packages:${PYTHONPATH}
export PYTHONPATH=${HOME}/COMP597-starter-code/src/models/gflownet_lib/src:${PYTHONPATH}
