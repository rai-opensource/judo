# Image to build and run judo (sampling-based MPC on MuJoCo) without a GPU.
#
#   docker build -t judo:demo .
#   docker run --rm --init judo:demo                 # headless demo, a few minutes
#   docker run --rm --init judo:demo docker/run_tests.sh
#   docker run --rm --init judo:demo docker/run_benchmark.sh          # upstream `benchmark`
#   docker run --rm --init judo:demo docker/run_benchmark.sh task=leap_cube optimizer=ps   # one pair, as shipped
#   docker run --rm --init judo:demo docker/run_benchmark.sh switch   # with the task switch repaired
#   docker run --rm --init judo:demo python docker/plan_time.py       # Table II of the paper
#   docker run --rm --init -p 127.0.0.1:8080:8080 judo:demo judo      # browser GUI
#
# The environment is the repository's own pixi lock file (environment `dev`: Python, MuJoCo, dora, pytest).
FROM ghcr.io/prefix-dev/pixi:0.63.2-noble

# make: needed by cmake, not in the pixi environment
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl git make \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 1001 judo \
    && mkdir /judo && chown judo:judo /judo

USER judo
WORKDIR /judo
COPY --chown=judo:judo . /judo

RUN pixi install --locked -e dev && rm -rf /home/judo/.cache/rattler

# C++ rollout of the Spot tasks (same commands as `pixi run build`, with two jobs)
RUN pixi run --locked -e dev cmake -B mujoco_extensions/build -S mujoco_extensions \
    && pixi run --locked -e dev cmake --build mujoco_extensions/build -j2

# Meshes: public GitHub release of judo, and Spot from mujoco_menagerie
RUN pixi run --locked -e dev python -c "from judo import MODEL_PATH; from judo.utils.assets import download_and_extract_meshes; download_and_extract_meshes(str(MODEL_PATH)); from robot_descriptions import spot_mj_description"

ENV OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
ENTRYPOINT ["pixi", "run", "--locked", "-e", "dev"]
CMD ["docker/run_demo.sh"]
