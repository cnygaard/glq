#!/usr/bin/env bash
#
# GLQ installer — https://github.com/cnygaard/glq
#
#   curl -fsSL https://raw.githubusercontent.com/cnygaard/glq/main/install.sh | bash
#
# Creates a venv at ~/.glq/venv, installs glq into it, and hands over to
# `python -m glq.installer`, which discovers published checkpoints, sizes them against
# your GPU and wires up serving, a chat UI and the pi coding agent.
#
# Everything is wrapped in main() and called on the LAST line. That is deliberate: piping
# curl into bash executes whatever has arrived so far, so a connection dropped mid-transfer
# would otherwise run half an installer. With this layout a truncated file defines some
# functions and does nothing.
#
# It does not use sudo. If a system package is missing it tells you the apt line and stops,
# rather than escalating on your behalf. It also fetches nothing itself — pip and uv do all
# the downloading (uv is a wheel pip puts into the venv) — so the only curls in the installer
# are the nvm and rustup bootstraps in glq/installer, which pin the transport (see
# test_every_curl_invocation_pins_https_and_tls).

set -euo pipefail
IFS=$'\n\t'
umask 077

GLQ_HOME="${GLQ_HOME:-$HOME/.glq}"
GLQ_VENV="$GLQ_HOME/venv"
GLQ_VERSION="${GLQ_VERSION:-}"          # empty = latest on PyPI
GLQ_SOURCE="${GLQ_SOURCE:-}"            # empty = PyPI; else any pip spec (wheel/path/VCS)
DRY_RUN=0
ALLOW_ROOT=0
PREFLIGHT_ONLY=0
ASSUME_NO_GPU=0
MODIFY_PATH=1
SOURCE_HINT=""                          # set by ensure_venv_on_path, printed at the end
PASSTHRU=()

# uv does the package installs: pip fetches one file at a time, uv downloads in parallel.
# pip puts it into the venv and stays there too (`vllm download-kernels` runs FlashInfer's
# installer through pip). Pinned exactly, like vLLM: uv's resolver is part of what decides
# the environment, so a new uv is a change to test, not one to pick up. --no-uv or
# GLQ_USE_UV=0 installs with pip, as every release before this one did.
UV_SPEC="uv==0.13.13"
USE_UV="${GLQ_USE_UV:-1}"

# Overridable like GLQ_HOME so the distro mapping can be exercised without seven machines.
GLQ_OS_RELEASE="${GLQ_OS_RELEASE:-/etc/os-release}"

# Disk needed for torch + vLLM + one small checkpoint, measured on a clean box.
MIN_FREE_GB=25

# CUDA's crt/host_config.h refuses a host gcc newer than this. Verified against BOTH the real
# toolkit (13.3.1, a 4.1 GB install) and the pip nvidia/cu13 headers: both cap at 15, so
# installing the full toolkit does NOT raise it. fedora:44 ships gcc 16, which is why a source
# build there dies with "unsupported GNU version" on every .cu file.
MAX_NVCC_GCC=15

# The Pythons the serving stack installs on. vLLM 0.32.0 through 0.35.0 all declare
# `requires_python <3.15`, torch 2.13/2.14 publish wheels up to cp314, and glq's prebuilt
# wheels cover cp312-cp314. fedora:45's python3 is 3.15.2, and taking it (this script used to
# accept any python3 >= 3.12) gave a venv vLLM would not install into and a kernel with no
# prebuilt wheel, so it compiled under gcc 16, which CUDA refuses. Measured in the distro
# matrix, 2026-11-12.
MIN_PY_MINOR=12
MAX_PY_MINOR=14

# Tried in this order. Versioned names first: plain `python3` is the distro's newest, which
# on Fedora 45 is already past MAX_PY_MINOR while python3.14 sits beside it.
PY_CANDIDATES="python3.14 python3.13 python3.12 python3"

# The glibc vLLM's CPU build needs. Its wheels are tagged manylinux_2_39 from v0.30.0 through
# the pinned v0.35.0, so Ubuntu 22.04 (2.35), Debian 12 (2.36) and RHEL 9 (2.34) cannot
# install them, and glq supports CPU serving only on newer distributions. Checked here, before
# the PyTorch download, rather than left to pip's "not a supported wheel" in stage 2. The
# installer's cpu_wheel.py reads the same floor from the wheel's own name; a test keeps this
# constant equal to the tag it names. GPU installs use the CUDA build and are not held to it.
CPU_GLIBC_MIN="2.39"

say()  { printf '%s\n' "$*"; }
warn() { printf '\033[33m%s\033[0m\n' "$*" >&2; }
die()  { printf '\033[31merror: %s\033[0m\n' "$*" >&2; exit 1; }

run() {
    # This file runs under IFS=$'\n\t', which makes "$*" join with newlines and prints one
    # argument per line — unreadable, and it defeats the point of --dry-run. Restore a
    # space for the display expansion only; "$@" is unaffected.
    local IFS=' '
    if [ "$DRY_RUN" -eq 1 ]; then
        printf '  [dry-run] %s\n' "$*"
    else
        printf '  $ %s\n' "$*"
        "$@"
    fi
}

usage() {
    cat <<'USAGE'
GLQ installer

  --components LIST   core,vllm,picode,chat,quantize,bench,switchyard
                      (default: core,vllm,chat; 'bench' adds glq-bench's deps:
                      datasets for the quality tasks, pandas for decode_sweep;
                      'switchyard' builds the router for glq-code --switchyard
                      with cargo, installing Rust through rustup if needed)
  --model REPO_ID     checkpoint to serve     (default: chosen interactively)
  --chat WHICH        gradio | openwebui | none
  --glq-version VER   pin glq (default: latest release)
  --glq-source SPEC   install glq from a wheel, path or VCS ref instead of PyPI
  --yes               accept defaults, never prompt (and never start GLQ)
  --start/--no-start  start GLQ + the chat when done, or never offer to
  --list              list available checkpoints and exit
  --cpu               no-GPU install: skip the CUDA toolchain and serve on CPU
                      (vLLM CPU backend — expect single-digit tok/s)
  --preflight         check prerequisites and exit (changes nothing)
  --no-modify-path    don't append the venv bin dir to PATH in ~/.bashrc / ~/.zshrc
  --no-uv             install packages with pip rather than uv (slower). pip is also
                      used when pip has an index, proxy or certificate configured,
                      because uv does not read pip's settings
  --dry-run           print every command, change nothing
  --allow-root        permit running as root (not recommended)
  -h, --help          this message

Anything not listed here is passed through to `python -m glq.installer`.
USAGE
}

parse_args() {
    while [ $# -gt 0 ]; do
        case "$1" in
            --preflight)    PREFLIGHT_ONLY=1; shift ;;
            --cpu)          ASSUME_NO_GPU=1; PASSTHRU+=("--cpu"); shift ;;
            --assume-no-gpu) ASSUME_NO_GPU=1; PASSTHRU+=("--cpu"); shift ;;  # pre---cpu alias
            --no-modify-path) MODIFY_PATH=0; shift ;;
            --no-uv)        USE_UV=0; shift ;;
            --dry-run)      DRY_RUN=1; PASSTHRU+=("$1"); shift ;;
            --allow-root)   ALLOW_ROOT=1; shift ;;
            --glq-version)  [ $# -ge 2 ] || die "--glq-version needs a value"
                            GLQ_VERSION="$2"; shift 2 ;;
            --glq-source)   [ $# -ge 2 ] || die "--glq-source needs a value"
                            GLQ_SOURCE="$2"; shift 2 ;;
            -h|--help)      usage; exit 0 ;;
            *)              PASSTHRU+=("$1"); shift ;;
        esac
    done
}

# Distro id + the package manager that fixes a missing prerequisite there. Getting this
# wrong is worse than silence: telling a Fedora user to run apt-get reads as "this tool was
# not written for you". Derivatives are resolved through ID_LIKE (rocky/alma -> rhel,
# manjaro/steamos -> arch), with a generic fallback so an unknown distro still installs.
detect_distro() {
    DISTRO_ID=""; DISTRO_LIKE=""; DISTRO_NAME="unknown"
    if [ -r "$GLQ_OS_RELEASE" ]; then
        DISTRO_ID=$(   sed -n 's/^ID=//p'         "$GLQ_OS_RELEASE" | tr -d '"' | head -1)
        DISTRO_LIKE=$( sed -n 's/^ID_LIKE=//p'    "$GLQ_OS_RELEASE" | tr -d '"' | head -1)
        DISTRO_NAME=$( sed -n 's/^PRETTY_NAME=//p' "$GLQ_OS_RELEASE" | tr -d '"' | head -1)
        [ -n "$DISTRO_NAME" ] || DISTRO_NAME="$DISTRO_ID"
    fi
}

# `which` rides along on the RPM families. Nothing in this script needs it — everything
# here uses the `command -v` builtin — but vLLM's vendored deep_gemm locates nvcc with
# `subprocess.check_output(["which", "nvcc"])` in _find_cuda_home(). A missing binary is
# caught there, and the fallback is /usr/local/cuda, which does not exist when the CUDA
# toolchain came from pip wheels (the prebuilt-wheel path every user takes) — so the
# function trips `assert cuda_home is not None` and the engine core goes down after an
# install that reported success. Debian-family ships it in Essential debianutils; the RPM
# images that lack it are the minimal/container ones, and Fedora dropped it from default
# installs in favour of the shell builtin.
pkg_hint() {
    local id="$DISTRO_ID $DISTRO_LIKE"
    case " $id " in
        *ubuntu*|*debian*)          echo "sudo apt-get update && sudo apt-get install -y python3-venv python3-dev build-essential curl" ;;
        # RHEL 9 family BEFORE fedora: RHEL sets ID_LIKE=fedora, so a fedora-first pattern
        # would swallow it and hand out advice that does not work here. Two differences,
        # both measured in containers rather than assumed:
        #   * the default python3 is 3.9 — below glq's 3.12 floor — so an explicit
        #     python3.12 (in AppStream on UBI9/Alma/Amazon 2023) is required, otherwise
        #     pre-flight refuses again after the user has "fixed" it;
        #   * `curl` CONFLICTS with the preinstalled curl-minimal and aborts the whole dnf
        #     transaction, taking gcc with it. Asking for it is worse than omitting it.
        *rhel*|*centos*|*rocky*|*almalinux*|*amzn*)
                                    echo "sudo dnf install -y python3.12 python3.12-devel gcc-c++ which" ;;
        # python3.14 by name, not python3: Fedora 45's python3 is 3.15, past MAX_PY_MINOR, and
        # it packages python3.14 separately (a venv and pip work from it). On Fedora 43 and 44
        # and on Azure Linux 4.0, which lands here through ID_LIKE=fedora, both names resolve
        # to their default python3 / python3-devel (`dnf repoquery --whatprovides`, in each
        # image, 2026-11-12).
        *fedora*)                   echo "sudo dnf install -y python3.14 python3.14-devel gcc-c++ curl which" ;;
        *steamos*)                  echo "sudo steamos-readonly disable && sudo pacman -Syu --needed --noconfirm python gcc curl   # or use distrobox" ;;
        *arch*|*manjaro*|*endeavouros*)
                                    echo "sudo pacman -Syu --needed --noconfirm python gcc curl" ;;
        # glibc-devel explicitly: on the minimal Azure Linux core image `gcc-c++` does NOT
        # pull the libc headers, unlike Fedora/RHEL's gcc-c++ or Debian's build-essential.
        # Without it pre-flight passes and the kernel build then dies on
        # `features.h: No such file or directory` — 16 times in one distro-matrix run.
        # Verified in the container: `tdnf install -y glibc-devel` provides /usr/include/features.h.
        # kernel-headers as well as glibc-devel: on 3.0 neither gcc-c++ nor glibc-devel
        # pulls /usr/include/linux/limits.h, and the JIT build dies on it (measured: 161
        # such errors in one distro-matrix leg; `tdnf install -y kernel-headers` fixes it).
        # This branch is 3.0 and CBL-Mariner only now — 4.0 rebased onto Fedora, declares
        # ID_LIKE=fedora, and its dnf pulls both headers with glibc-devel, so it matches
        # the *fedora* case above and needs neither named.
        *azurelinux*|*mariner*)     echo "sudo tdnf install -y python3-devel gcc-c++ glibc-devel kernel-headers curl which" ;;
        # python3-sqlite3 explicitly: SUSE ships the sqlite3 stdlib module as its own
        # package, and vLLM imports it (v1/structured_output/backend_xgrammar.py), so
        # without it the install succeeds and the SERVER dies on
        # `ModuleNotFoundError: No module named 'sqlite3'`. Measured in
        # opensuse/tumbleweed: after this hint's own python3-devel gcc-c++ curl which,
        # `python3 -c "import sqlite3"` still fails; adding python3-sqlite3 fixes it.
        *suse*|*sles*)              echo "sudo zypper install -y python3-devel python3-sqlite3 gcc-c++ curl which" ;;
        *)                          echo "install with your package manager: python3 (>=3.12) + venv, gcc, curl" ;;
    esac
}

# Where to get a gcc old enough for nvcc, per distro. Two lines are measured in containers:
#   fedora:44          `dnf install gcc15 gcc15-c++` provides /usr/bin/g++-15, and pointing
#                      nvcc at it removed every "unsupported GNU version" error (6 -> 0).
#   opensuse/tumbleweed  default gcc is 16, and `zypper install -y gcc15-c++` provides
#                      /usr/bin/g++-15 — verified in the image after a source-install leg
#                      failed there with 199 of those errors.
# The Debian and Arch lines follow each distro's usual naming and are NOT verified — they
# are a starting point, not a promise.
compat_gcc_hint() {
    case " $DISTRO_ID $DISTRO_LIKE " in
        *fedora*)                   echo "sudo dnf install -y gcc${MAX_NVCC_GCC} gcc${MAX_NVCC_GCC}-c++" ;;
        *ubuntu*|*debian*)          echo "sudo apt-get install -y g++-${MAX_NVCC_GCC}   # unverified" ;;
        *arch*|*manjaro*|*endeavouros*)
                                    echo "sudo pacman -S --needed gcc${MAX_NVCC_GCC}   # unverified" ;;
        *suse*|*sles*)              echo "sudo zypper install -y gcc${MAX_NVCC_GCC}-c++" ;;
        *)                          echo "install a gcc <= ${MAX_NVCC_GCC} with your package manager" ;;
    esac
}

# Driver 620 renamed two things nvidia-smi reports. Its header prints `KMD Version` and
# `CUDA UMD Version` where older drivers print `Driver Version` and `CUDA Version`, and its
# `driver_version` query field is deprecated in favour of `kmd_version`, a field older drivers
# do not know (they exit 2 with 'Field "kmd_version" is not a valid field to query.'). Matching
# only the old header left the cuda line empty on every 620 machine (0.8.40 distro matrix,
# 620.70.10, all 12 images).

# "name, memory, driver version" of the first GPU.
gpu_summary() {
    local out
    if out=$(nvidia-smi --query-gpu=name,memory.total,kmd_version --format=csv,noheader 2>/dev/null) \
       && [ -n "$out" ]; then
        printf '%s\n' "$out" | head -1
    else
        nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>/dev/null | head -1
    fi
}

# The newest CUDA the driver supports, from the nvidia-smi header.
driver_cuda_version() {
    nvidia-smi 2>/dev/null \
        | sed -n 's/.*CUDA \(UMD \)\{0,1\}Version: *\([0-9.]*\).*/\2/p' | head -1
}

# The minor version of Python 3 interpreter $1; fails if it does not run.
py_minor() {
    "$1" -c 'import sys; print(sys.version_info[1] if sys.version_info[0] == 3 else -1)' 2>/dev/null
}

# The first of PY_CANDIDATES within MIN_PY_MINOR..MAX_PY_MINOR (mode "supported"), or the first
# one past MAX_PY_MINOR (mode "newer", to say why it was passed over). Prints nothing if none.
pick_python() {
    local mode="$1" IFS=' ' c m
    for c in $PY_CANDIDATES; do
        command -v "$c" >/dev/null 2>&1 || continue
        m=$(py_minor "$c") || continue
        case "$m" in ''|*[!0-9]*) continue ;; esac
        if [ "$mode" = newer ]; then
            [ "$m" -gt "$MAX_PY_MINOR" ] && { printf '%s' "$c"; return 0; }
        elif [ "$m" -ge "$MIN_PY_MINOR" ] && [ "$m" -le "$MAX_PY_MINOR" ]; then
            printf '%s' "$c"; return 0
        fi
    done
    return 0
}

# This machine's glibc as MAJOR.MINOR, or nothing on musl or when getconf cannot say.
host_glibc() {
    local v
    v=$(getconf GNU_LIBC_VERSION 2>/dev/null) || return 0
    v=${v##* }                           # "glibc 2.39" -> "2.39"
    case "$v" in
        [0-9]*.[0-9]*) v=${v%%[!0-9.]*}; printf '%s' "$v" ;;
    esac
    return 0
}

# True when version $1 is below version $2, both MAJOR.MINOR, compared as numbers: as text
# 2.4 sorts after 2.39.
version_below() {
    local a_major=${1%%.*} b_major=${2%%.*} a_minor b_minor
    a_minor=${1#*.}; a_minor=${a_minor%%.*}
    b_minor=${2#*.}; b_minor=${b_minor%%.*}
    [ "$a_major" -lt "$b_major" ] || { [ "$a_major" -eq "$b_major" ] && [ "$a_minor" -lt "$b_minor" ]; }
}

preflight() {
    local blockers=0 glibc="" glibc_short=0
    detect_distro
    say ""
    say "Pre-flight checks"
    say "  distro:  $DISTRO_NAME${DISTRO_ID:+  (id=$DISTRO_ID${DISTRO_LIKE:+, like=$DISTRO_LIKE})}"
    # Printed even when everything passes: it tells the user this installer recognised
    # their distro, and gives them the command up-front if a later step needs it.
    say "  packages on this distro: $(pkg_hint)"
    case " $DISTRO_ID " in
        *steamos*) say "           note: SteamOS ships a read-only root filesystem — a plain"
                   say "           pacman install fails until you run steamos-readonly disable" ;;
    esac

    # python
    local py="" pyver="" newer=""
    py="$(pick_python supported)"
    if [ -n "$py" ]; then
        pyver="$("$py" --version 2>&1)"
        say "  python:  $pyver  ($py)"
        if "$py" -c 'import venv' 2>/dev/null; then
            say "  venv:    available"
        else
            warn "  venv:    MISSING — the installer cannot create a virtualenv"; blockers=$((blockers+1))
        fi
    else
        newer="$(pick_python newer)"
        if [ -n "$newer" ]; then
            warn "  python:  $("$newer" --version 2>&1) ($newer) is newer than vLLM supports (3.$MIN_PY_MINOR-3.$MAX_PY_MINOR); install python3.$MAX_PY_MINOR beside it"
        else
            warn "  python:  MISSING or older than 3.$MIN_PY_MINOR (glq needs >= 3.$MIN_PY_MINOR)"
        fi
        blockers=$((blockers+1))
    fi

    command -v curl >/dev/null 2>&1 && say "  curl:    present" || {
        warn "  curl:    MISSING"; blockers=$((blockers+1)); }

    # A C compiler is needed for the CUDA extension's first-run JIT build.
    #
    # Specifically a C++ one: glq_bindings.cpp is C++, and nvcc drives a C++ host compiler.
    # This used to accept `gcc || cc`, which a C-only toolchain satisfies — so on RPM distros,
    # where the `gcc` package is the C compiler alone and `cc1plus` ships in `gcc-c++`,
    # pre-flight reported the machine ready and the build then died with
    # `gcc: fatal error: cannot execute 'cc1plus'`. Measured on fedora:43. Debian-family hid
    # it because build-essential pulls g++ along with gcc.
    if command -v c++ >/dev/null 2>&1 || command -v g++ >/dev/null 2>&1; then
        say "  c++:     present (needed to JIT-build the CUDA extension)"
    elif command -v gcc >/dev/null 2>&1 || command -v cc >/dev/null 2>&1; then
        warn "  c++:     MISSING (a C compiler is present, but the extension is C++)"
        warn "           install it with:  $(pkg_hint)"
    else
        warn "  c++:     MISSING — the fused CUDA kernel cannot be built; GLQ falls back to CPU"
    fi

    # A host gcc newer than CUDA accepts. Deliberately NOT a blocker: since 0.8.6 the prebuilt
    # wheels cover cp312-cp314, so the common path compiles nothing and is unaffected. Only a
    # source install (--glq-source) reaches nvcc, and for that the fix is a compat compiler
    # plus NVCC_CCBIN — measured to remove the error entirely on fedora:44.
    #
    # On a pristine image there is no gcc yet, so this says nothing on the FIRST pre-flight
    # run and appears on the second, once the package advice above has been followed. That is
    # the order the installer is used in (pre-flight -> install packages -> pre-flight), and
    # guessing the version of a compiler that is not installed would be worse than silence.
    local gccmaj=""
    if command -v gcc >/dev/null 2>&1; then
        gccmaj=$(gcc -dumpversion 2>/dev/null | cut -d. -f1)
    fi
    if [ -n "$gccmaj" ] && [ "$gccmaj" -gt "$MAX_NVCC_GCC" ] 2>/dev/null; then
        say "  nvcc:    host gcc is $gccmaj; CUDA supports <= $MAX_NVCC_GCC"
        say "           prebuilt wheels are unaffected — they compile nothing"
        say "           to build from source:  $(compat_gcc_hint)"
        say "           then:  export NVCC_CCBIN=/usr/bin/g++-$MAX_NVCC_GCC"
    fi

    # GPU. Absent is a warning, never a blocker: CPU dequantize-then-matmul is supported.
    if [ "$ASSUME_NO_GPU" -eq 0 ] && command -v nvidia-smi >/dev/null 2>&1 \
       && nvidia-smi --query-gpu=name --format=csv,noheader >/dev/null 2>&1; then
        say "  gpu:     $(gpu_summary)"
        say "  cuda:    $(driver_cuda_version)"
    else
        warn "  gpu:     no NVIDIA GPU detected — GLQ will serve on CPU (vLLM CPU backend; expect single-digit tok/s)"
        case " $DISTRO_ID " in
            *steamos*) warn "           SteamOS/Steam Deck is AMD; the CUDA fast path is unavailable there" ;;
        esac
        # Only the CPU path is held to it: see CPU_GLIBC_MIN. An unreadable glibc (musl) is
        # left to pip rather than refused on a guess.
        glibc="$(host_glibc)"
        if [ -n "$glibc" ] && version_below "$glibc" "$CPU_GLIBC_MIN"; then
            warn "  glibc:   $glibc — vLLM's CPU build needs >= $CPU_GLIBC_MIN"
            glibc_short=1
        elif [ -n "$glibc" ]; then
            say "  glibc:   $glibc (vLLM's CPU build needs >= $CPU_GLIBC_MIN)"
        fi
    fi

    # No awk: openSUSE Tumbleweed and Photon base images ship none, and its absence both
    # leaked `awk: command not found` into the user's terminal and silently skipped this
    # gate — on exactly the minimal images most likely to be short of disk. `df -P` keeps
    # each filesystem on one line, `tr` squeezes the column padding so `cut` can take the
    # Available field, and the shell does the KiB -> GiB division awk was doing.
    local freekb freeg
    freekb=$(df -Pk "$HOME" 2>/dev/null | tail -1 | tr -s ' ' | cut -d' ' -f4)
    freeg=""
    case "$freekb" in
        ''|*[!0-9]*) ;;                  # df missing or unparseable — skip, do not guess
        *) freeg=$(( freekb / 1024 / 1024 )) ;;
    esac
    if [ -n "$freeg" ]; then
        if [ "$freeg" -lt "$MIN_FREE_GB" ]; then
            warn "  disk:    ${freeg} GB free in \$HOME — torch + vLLM + a checkpoint want >= ${MIN_FREE_GB} GB"
        else
            say "  disk:    ${freeg} GB free in \$HOME"
        fi
    fi

    # Before the package advice: no package fixes a glibc, and main's "install the packages
    # above" would send the user after the wrong thing.
    if [ "$glibc_short" -eq 1 ]; then
        say ""
        die "glq serves on the CPU only on distributions with glibc >= $CPU_GLIBC_MIN (Ubuntu 24.04, Fedora 40, Debian 13 or newer): vLLM's CPU build needs it, and this machine has glibc $glibc. Use a newer distribution, or a machine with an NVIDIA GPU, where glq installs vLLM's CUDA build instead."
    fi

    if [ "$blockers" -gt 0 ]; then
        say ""
        warn "$blockers prerequisite(s) missing. Install them with:"
        warn "    $(pkg_hint)"
        return 1
    fi
    say ""
    return 0
}

check_not_root() {
    # Running an installer as root puts a venv full of root-owned files in /root and is a
    # habit worth not teaching. Nothing here needs privileges.
    if [ "${EUID:-$(id -u)}" -eq 0 ] && [ "$ALLOW_ROOT" -eq 0 ]; then
        die "refusing to run as root. Re-run as a normal user, or pass --allow-root."
    fi
}

find_python() {
    # The same choice pre-flight reported, so the venv is built on the interpreter it named.
    local py
    py="$(pick_python supported)"
    [ -n "$py" ] && { printf '%s' "$py"; return 0; }
    die "no Python 3.$MIN_PY_MINOR-3.$MAX_PY_MINOR found (vLLM does not install on a newer one). Install one, e.g.: $(pkg_hint)"
}

check_venv_module() {
    local py="$1"
    "$py" -c 'import venv' 2>/dev/null && return 0
    die "Python is missing the venv module. Install it with:
    sudo apt-get update && sudo apt-get install -y python3-venv"
}

create_venv() {
    local py="$1"
    if [ -x "$GLQ_VENV/bin/python" ]; then
        say "== reusing existing venv at $GLQ_VENV"
        return 0
    fi
    say "== creating venv at $GLQ_VENV"
    run mkdir -p "$GLQ_HOME"
    run "$py" -m venv "$GLQ_VENV"
}

# Where pip is told to fetch from, or connect through, as a phrase to print; nothing when
# there is no such setting. uv reads neither pip.conf nor PIP_* variables, so with one of
# these set, a uv install would go around the mirror, proxy or certificate set up for pip.
# Other settings (cache-dir, timeout, ...) change nothing about where packages come from.
# The files are pip's own list: site-wide, per user, the venv's, then PIP_CONFIG_FILE, which
# turns them all off when it is /dev/null. glq/installer/pipcmd.py applies the same rule
# for a `glq-setup` run on its own.
pip_network_setting() {
    local IFS=' ' key var f found
    for key in INDEX_URL EXTRA_INDEX_URL FIND_LINKS NO_INDEX TRUSTED_HOST CERT CLIENT_CERT PROXY; do
        var="PIP_$key"
        if [ -n "${!var:-}" ]; then
            printf '%s is set' "$var"
            return 0
        fi
    done
    if [ "${PIP_CONFIG_FILE:-}" = /dev/null ]; then
        return 0
    fi
    local files=() d
    IFS=':'
    for d in ${XDG_CONFIG_DIRS:-/etc/xdg}; do
        if [ -n "$d" ]; then files+=("$d/pip/pip.conf"); fi
    done
    IFS=' '
    files+=(/etc/pip.conf "${XDG_CONFIG_HOME:-$HOME/.config}/pip/pip.conf" \
            "$HOME/.pip/pip.conf" "$GLQ_VENV/pip.conf")
    if [ -n "${PIP_CONFIG_FILE:-}" ]; then files+=("$PIP_CONFIG_FILE"); fi
    for f in "${files[@]}"; do
        [ -r "$f" ] || continue
        if found=$(grep -m1 -oE '^[[:space:]]*(index[-_]url|extra[-_]index[-_]url|find[-_]links|no[-_]index|trusted[-_]host|cert|client[-_]cert|proxy)[[:space:]]*[=:]' "$f"); then
            printf '%s sets %s' "$f" "$(printf '%s' "$found" | tr -d ' \t=:' | tr '_' '-')"
            return 0
        fi
    done
    return 0
}

# uv by default; pip when asked (--no-uv, GLQ_USE_UV=0), or when pip carries a setting uv
# would not read. Said either way: it decides whose messages the user reads if an install
# fails.
choose_installer() {
    local why
    if [ "$USE_UV" -eq 0 ]; then
        say "== installing packages with pip (--no-uv / GLQ_USE_UV=0)"
        return 0
    fi
    why="$(pip_network_setting)"
    if [ -n "$why" ]; then
        USE_UV=0
        say "== installing packages with pip: $why, which uv does not read"
    fi
}

# pip installs uv into the venv. If that fails (a mirror without uv, a platform without a uv
# wheel), the installs go through pip, as they did before uv.
bootstrap_uv() {
    [ "$USE_UV" -eq 1 ] || return 0
    say "== installing $UV_SPEC into the venv; it does the package installs (--no-uv: pip)"
    if ! run "$GLQ_VENV/bin/pip" install "$UV_SPEC"; then
        warn "could not install $UV_SPEC; installing with pip instead"
        USE_UV=0
    fi
}

# The distribution a spec installs: `cuda-toolkit[nvcc,cccl]==$ver` -> cuda-toolkit.
# The one spec here that is a path, URL or VCS ref is --glq-source, which is glq.
dist_name() {
    if [ -n "$GLQ_SOURCE" ] && [ "$1" = "$GLQ_SOURCE" ]; then
        printf 'glq\n'
    else
        printf '%s\n' "${1%%[][<>=!~;@ ]*}"
    fi
}

# pip_install [--upgrade] SPEC...  — install into the venv with `uv pip install` when
# USE_UV=1, and otherwise with pip, exactly as before. The uv form differs in three places
# (glq/installer/pipcmd.py has the full reasons):
#   * --upgrade-package for each spec, because uv's --upgrade lets every package move;
#   * --compile-bytecode, because uv otherwise leaves the .pyc files to the first vllm start;
#   * --reinstall-package glq for --glq-source, because uv reuses its cached build of a local
#     directory until that directory's pyproject.toml changes, and would install stale code.
pip_install() {
    local upgrade=0 spec name
    if [ "${1:-}" = "--upgrade" ]; then
        upgrade=1
        shift
    fi
    if [ "$USE_UV" -eq 0 ]; then
        if [ "$upgrade" -eq 1 ]; then
            run "$GLQ_VENV/bin/pip" install --upgrade "$@"
        else
            run "$GLQ_VENV/bin/pip" install "$@"
        fi
        return
    fi
    local cmd=("$GLQ_VENV/bin/uv" pip install --python "$GLQ_VENV/bin/python" --compile-bytecode)
    for spec in "$@"; do
        name="$(dist_name "$spec")"
        if [ "$upgrade" -eq 1 ]; then cmd+=(--upgrade-package "$name"); fi
        if [ -n "$GLQ_SOURCE" ] && [ "$name" = glq ]; then cmd+=(--reinstall-package glq); fi
    done
    run "${cmd[@]}" "$@"
}

install_cuda_toolchain() {
    # nvcc + the CCCL headers NVIDIA's cuda_fp16.h includes, at the version torch already
    # chose. Deliberately a SEPARATE pip call: resolved alongside glq, pip picks the newest
    # cuda-toolkit, finds it incompatible with torch's exact pin, backtracks, and silently
    # downgrades torch (measured: 2.13.0 -> 2.10.0, after which CUDA_HOME stops resolving).
    # Naming the version already installed cannot move torch, and hardcodes nothing.
    say "== installing the CUDA build toolchain"
    if [ "$DRY_RUN" -eq 1 ]; then
        say "  [dry-run] would install cuda-toolkit[nvcc,cccl] at torch's own pinned version"
        return 0
    fi
    local ver
    ver=$("$GLQ_VENV/bin/python" -c \
        'import importlib.metadata as m; print(m.version("cuda-toolkit"))' 2>/dev/null || true)
    if [ -z "$ver" ]; then
        warn "torch did not pin cuda-toolkit here; skipping nvcc/cccl."
        warn "  GLQ compiles its kernels on first use — if that fails it will say why."
        return 0
    fi
    pip_install --upgrade "cuda-toolkit[nvcc,cccl]==$ver"
    repair_cuda_wheel_layout
}

repair_cuda_wheel_layout() {
    # Give the wheels the layout every CUDA build system expects. They install
    #
    #     nvidia/cu13/lib/libcudart.so.13
    #
    # with no unversioned `libcudart.so` (the only name `-lcudart` resolves through) and no
    # `lib64/` (the directory build systems pass to -L). glq works around this for its own
    # build, but it is not the only thing compiling CUDA in here: vLLM JIT-builds flashinfer
    # at engine start and dies on the same link line. Measured in a container — GLQ's kernels
    # baked, `--verify` green, and vLLM still could not start.
    #
    # Done here rather than delegated to `glq.installer`, because that is whatever glq got
    # installed: every published release predates this, so a new installer would depend on a
    # new glq to fix the venv it just created.
    #
    # Scope: the venv this script created, nothing else. Symlinks only, beside files pip
    # just wrote, never over an existing name — so a wheel that starts shipping them, or a
    # real system toolkit, is untouched.
    [ -x "$GLQ_VENV/bin/python" ] || {
        warn "not a venv at $GLQ_VENV — skipping the CUDA layout repair"
        return 0
    }
    say "== normalising the CUDA wheel layout in the venv (lib64/, libcudart.so)"
    local libdir real base made=0
    for libdir in "$GLQ_VENV"/lib/python*/site-packages/nvidia/*/lib; do
        [ -d "$libdir" ] || continue
        for real in "$libdir"/lib*.so.*; do
            [ -e "$real" ] || continue
            base="${real%%.so.*}.so"
            if [ ! -e "$base" ] && [ ! -L "$base" ]; then
                ln -s "$(basename "$real")" "$base" 2>/dev/null && made=$((made+1))
            fi
        done
        if [ ! -e "${libdir%/lib}/lib64" ] && [ ! -L "${libdir%/lib}/lib64" ]; then
            ln -s lib "${libdir%/lib}/lib64" 2>/dev/null && made=$((made+1))
        fi
    done
    say "   $made symlink(s) created under $GLQ_VENV"
}

install_glq() {
    # --glq-source takes any pip spec: a built wheel, a checkout, a VCS ref. install.sh is
    # a bootstrap that pip-installs glq from PyPI, so without this an install can never be
    # newer than the last release — a fork, an RC, or a fix under test cannot be installed
    # by its own installer, and a container cannot validate one.
    local spec="glq"
    [ -n "$GLQ_VERSION" ] && spec="glq==$GLQ_VERSION"
    [ -n "$GLQ_SOURCE" ] && spec="$GLQ_SOURCE"
    # GLQ compiles its CUDA kernels on first use, so the build toolchain is a runtime
    # requirement: ninja (torch's extension builder), plus nvcc and the CCCL headers that
    # NVIDIA's own cuda_fp16.h includes. ninja rides along with glq — it constrains nothing.
    say "== installing $spec + build toolchain (this pulls PyTorch and takes a few minutes)"
    run "$GLQ_VENV/bin/pip" install --upgrade pip
    bootstrap_uv
    pip_install --upgrade "$spec" ninja
    # GLQ_ASSUME_GPU=1 is a test hook: the suite runs on no-GPU machines but must
    # still assert the GPU branch's behavior (mirrors ASSUME_NO_GPU in pre-flight).
    if [ "${GLQ_ASSUME_GPU:-0}" -eq 1 ] || { [ "$ASSUME_NO_GPU" -eq 0 ] \
       && command -v nvidia-smi >/dev/null 2>&1 \
       && nvidia-smi --query-gpu=name --format=csv,noheader >/dev/null 2>&1; }; then
        install_cuda_toolchain
    else
        # The CUDA kernels can never build or run here, and the CPU extension ships
        # prebuilt in the wheel (JIT needs only a C++ compiler) — pip-installing nvcc
        # would cost minutes and gigabytes for a toolchain nothing invokes.
        say "== no NVIDIA GPU — skipping the CUDA build toolchain (serving uses the vLLM CPU backend)"
    fi
}

ensure_venv_on_path() {
    # Every instruction this installer prints, and every model-card snippet, uses the venv
    # by absolute path — so nothing ever puts $GLQ_VENV/bin on PATH. That is fine until a
    # tool inside the venv is invoked by bare name from another tool: FlashInfer JIT-builds
    # its sm_120 sampler at engine start and runs `ninja` via subprocess, which resolves
    # through PATH and kills EngineCore with FileNotFoundError on an otherwise perfect
    # install. Appending (not prepending) keeps the system python/pip winning; only names
    # the system lacks — ninja, vllm, glq-* — fall through to the venv.
    #
    # The interactive rc file (.bashrc / .zshrc) rather than ~/.profile: Ubuntu's stock
    # .bashrc returns early for non-interactive shells, and the interactive-ssh session is
    # exactly where users type the bare commands. Non-interactive invocations should keep
    # passing explicit env. The file follows the LOGIN shell ($SHELL), not the shell
    # running this script — the one-liner always executes under bash, so $SHELL is the
    # only signal a zsh user emits.
    # Export for THIS process first, unconditionally: the rc-file append below cannot
    # reach the shell that is already running install.sh, and this process's env is what
    # hand_over — and its offer to start glq-chat — inherits. Measured: a chat started
    # right after installing crashed with FileNotFoundError: 'ninja', because FlashInfer's
    # JIT resolves tools via PATH and the freshly-appended rc line had never been sourced.
    # The export dies with the script, so it breaks nothing --no-modify-path promises.
    local was_on_path=0
    case ":$PATH:" in *":$GLQ_VENV/bin:"*) was_on_path=1 ;; esac
    [ "$was_on_path" -eq 1 ] || export PATH="$PATH:$GLQ_VENV/bin"
    if [ "$MODIFY_PATH" -eq 0 ]; then
        say "== not touching shell rc files (--no-modify-path); this session still finds "
        say "   the venv's tools"
        return 0
    fi
    if [ "$was_on_path" -eq 1 ]; then
        say "== $GLQ_VENV/bin is already on PATH — not touching shell rc files"
        return 0
    fi
    local rc name
    case "$(basename "${SHELL:-bash}")" in
        bash) name=".bashrc" ;;
        zsh)  name=".zshrc" ;;
        *)
            # fish and friends do not speak POSIX `export`; writing bash syntax into
            # their config would break every new shell. Print the line, let the user
            # place it.
            say "== login shell $(basename "${SHELL:-?}") — add this yourself if wanted:"
            say '   export PATH="$PATH:'"$GLQ_VENV"'/bin"'
            return 0 ;;
    esac
    rc="$HOME/$name"
    # This terminal lacks the venv (was_on_path is 0 here) whether the line goes in now or
    # an earlier install put it there, so the closing hint is owed either way.
    SOURCE_HINT="source ~/$name"
    if [ -f "$rc" ] && grep -qF "$GLQ_VENV/bin" "$rc"; then
        say "== $rc already references $GLQ_VENV/bin — leaving it as is"
        return 0
    fi
    if [ "$DRY_RUN" -eq 1 ]; then
        printf '  [dry-run] append to %s: export PATH="$PATH:%s/bin"\n' "$rc" "$GLQ_VENV"
        return 0
    fi
    say "== appending $GLQ_VENV/bin to PATH in $rc (opt out: --no-modify-path)"
    printf '\n# added by glq install.sh — lets ninja/vllm/glq-* resolve by name (remove with the export)\nexport PATH="$PATH:%s/bin"\n' "$GLQ_VENV" >> "$rc"
    say "   takes effect in new terminals; for this one, see the last line of the install"
}

hand_over() {
    # GLQ_USE_UV carries the front-end choice: glq.installer does the vLLM, chat and extras
    # installs, and has to use what was chosen here, fallbacks included.
    #
    # PYTHONSAFEPATH=1 is `python -P` as an environment variable: Python leaves the current
    # directory off sys.path. `-m` otherwise puts it first, so run from inside a glq checkout
    # (a devcontainer terminal opens in the workspace), stage two imported the checkout's
    # installer instead of the glq installed above. Measured 2026-12-19: glq 0.8.45 in the
    # venv, with the vLLM and transformers pins of the older branch the checkout was on.
    # The variable rather than the flag, because it is inherited: every release's installer
    # verifies itself in a new `python -m glq.installer --verify`, and a venv kept from
    # before glq 0.8.17 can be Python 3.10, which stops at -P but ignores the variable.
    say "== configuring"
    if [ "$DRY_RUN" -eq 1 ] && [ ! -x "$GLQ_VENV/bin/python" ]; then
        say "  [dry-run] would run: GLQ_USE_UV=$USE_UV PYTHONSAFEPATH=1 $GLQ_VENV/bin/python -m glq.installer ${PASSTHRU[*]:-}"
        return 0
    fi
    GLQ_USE_UV="$USE_UV" PYTHONSAFEPATH=1 "$GLQ_VENV/bin/python" -m glq.installer ${PASSTHRU[@]+"${PASSTHRU[@]}"}
}

# The last thing printed. install.sh runs as a child of the user's shell, and no child can
# change its parent's PATH: neither the export in ensure_venv_on_path nor sourcing the rc file
# in here reaches the terminal the one-liner was typed into. Only the user can, so it goes
# after glq-setup's summary, where it is still on screen when the install ends.
say_source_hint() {
    [ -n "$SOURCE_HINT" ] || return 0
    say ""
    say "glq-chat, glq-code and glq-setup run by name in new terminals. In this one, first run:"
    say "    $SOURCE_HINT"
}

main() {
    parse_args "$@"

    # Both decide which glq gets installed; letting one silently win installs a version the
    # user did not ask for.
    if [ -n "$GLQ_SOURCE" ] && [ -n "$GLQ_VERSION" ]; then
        die "--glq-source and --glq-version are mutually exclusive: --glq-source already
    names exactly what to install."
    fi
    case "$USE_UV" in
        0|1) ;;
        *) die "GLQ_USE_UV must be 0 (pip) or 1 (uv), not '$USE_UV'" ;;
    esac

    # --preflight comes BEFORE the root check on purpose. It changes nothing, and the
    # people most likely to run it as root are the ones who need it most: anyone inside a
    # container, where uid 0 is the default. Refusing to even report what is missing, on
    # account of a guard that exists to protect the *install*, helps nobody.
    if [ "$PREFLIGHT_ONLY" -eq 1 ]; then
        preflight || die "pre-flight failed — install the packages above and re-run"
        say "Pre-flight OK. Run without --preflight to install."
        exit 0
    fi

    check_not_root
    preflight || die "pre-flight failed — install the packages above and re-run"

    say "GLQ installer"
    say "  target: $GLQ_VENV"
    [ "$DRY_RUN" -eq 1 ] && warn "  dry-run: nothing will be installed"

    local py
    py="$(find_python)"
    say "  python: $py ($("$py" --version 2>&1))"
    check_venv_module "$py"

    create_venv "$py"
    choose_installer
    install_glq
    ensure_venv_on_path
    hand_over
    say_source_hint
}

main "$@"
