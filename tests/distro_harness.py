"""Bash fragments the distro matrix (`test_installer_distros.py`) runs inside each container.

Kept here rather than in that module so `test_distro_harness.py` can exercise them locally:
importing the matrix module probes Docker and a GPU at import time.
"""

#: Run after `useradd … tester` and before the first real `su tester`. `su` on PATH is not
#: `su` working: Azure Linux 4.0's base image ships su and `/etc/pam.d/su`, but not the pam
#: package whose modules that file names (pam_rootok.so, pam_wheel.so, …). Every `su tester`
#: there printed `su: Module is unknown`, so the 0.8.40 source leg showed `D_EXIT=1` and read
#: as an install failure when nothing about glq had run. Installing pam fixes it (checked in
#: the image). Like `useradd`/`su`/`which`, pam is a harness prerequisite, not glq's, so it
#: stays out of the pre-flight set. Logs go to $HLOG (default /tmp) so the local test can keep
#: them in its own directory.
SU_WORKS = r"""
HLOG=${HLOG:-/tmp}
if ! su tester -c true >"$HLOG/su_probe.log" 2>&1; then
    {   if   command -v dnf  >/dev/null 2>&1; then dnf install -y pam
        elif command -v tdnf >/dev/null 2>&1; then tdnf install -y pam
        fi
    } >>"$HLOG/harness_prereq.log" 2>&1 || true
    su tester -c true >"$HLOG/su_probe.log" 2>&1 || {
        echo "HARNESS_PREREQ_MISSING=su (on PATH, but cannot switch to tester)"
        cat "$HLOG/su_probe.log"; tail -5 "$HLOG/harness_prereq.log" 2>/dev/null; exit 90; }
fi
"""
