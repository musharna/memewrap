#!/usr/bin/env bash
# The nightly mutation job in miniature, run on every PR (tests.yml).
#
# From 2026-10-28 to 2026-12-11 every nightly mutation run (43 of them) aborted
# before it checked a single mutant. The nightly pins mutmut exactly and lets
# pytest float; pytest 9.2.0 removed the private Item._nodeid that mutmut
# 3.7.0's stats hook read, so stats collection crashed at the teardown of the
# first test that reached mutated code. The nightly gate was red every night,
# but nothing at PR time ran mutmut, and four PRs merged while it was red.
#
# This installs what the nightly installs -- its OWN mutmut pin, read from its
# workflow so the two cannot drift, beside whatever pytest this checkout
# resolves -- and runs mutmut on one small module. mutmut's stats phase runs
# the WHOLE suite inside mutants/, so anything that is red only there (a file
# missing from also_copy, a test that assumes the checkout path) fails this too.
#
# usage: bash scripts/mutation-smoke.sh [module]    (default: memewrap.tools)
# Like the nightly, it installs into ./.venv. It deletes ./mutants first: a
# cached mutants/mutmut-stats.json makes mutmut skip the stats phase, which is
# the phase that broke.
set -euo pipefail
cd "$(dirname "$0")/.."

# The nightly's first step: a repo whose suite cannot run under mutmut says why
# in this file, and the nightly skips mutation and prints the reason. This
# follows the same switch, the same visible way; otherwise an opted-out repo
# would be failed on every PR by a check it had turned off.
optout=.github/mutation-opt-out.md
if [ -f "$optout" ]; then
	echo "::notice::mutation opted out: $(head -1 "$optout")"
	if [ -n "${GITHUB_STEP_SUMMARY:-}" ]; then
		{
			echo "## Mutation smoke skipped: mutation testing opted out"
			cat "$optout"
		} >>"$GITHUB_STEP_SUMMARY"
	fi
	exit 0
fi

module=${1:-memewrap.tools}
nightly=.github/workflows/nightly-guardrails.yml

# The nightly's install line, e.g.  uv pip install "mutmut==3.8.1" pytest
install=$(grep -E '^[[:space:]]*uv pip install [^#]*mutmut==' "$nightly" || true)
if [ "$(grep -c . <<<"$install" || true)" != 1 ]; then
	echo "::error::expected exactly one 'uv pip install ... mutmut==X' line in $nightly, found: ${install:-none}"
	exit 1
fi
pin=$(grep -oE 'mutmut==[0-9]+(\.[0-9]+)*' <<<"$install")

# The rest of the nightly's install step, in its order.
if [ -x scripts/guardrails-setup.sh ]; then bash scripts/guardrails-setup.sh; fi
uv sync --all-extras --dev
if [ -f requirements-dev.txt ]; then uv pip install -r requirements-dev.txt; fi
uv pip install "$pin" pytest
echo "smoke: $(uv run python -V); $(uv pip list | grep -E '^(mutmut|pytest) ' | tr -s ' ' | tr '\n' ';')"

rm -rf mutants
set +e
PYTHONDONTWRITEBYTECODE=1 timeout 15m uv run mutmut run "$module.*"
rc=$?
set -e
results=$(uv run mutmut results --all true || true)

ours="^[[:space:]]+${module//./\\.}\\."
mine=$(grep -E "$ours" <<<"$results" || true)
total=$(grep -c . <<<"$mine" || true)
killed=$(grep -c ': killed$' <<<"$mine" || true)
unchecked=$(grep -c ': not checked$' <<<"$mine" || true)
elsewhere=$(grep -vE "$ours" <<<"$results" | grep -c ': not checked$' || true)
echo "smoke: $module: $total mutants, $killed killed, $unchecked not checked ($pin exited $rc); outside it: $elsewhere not checked"

fail=0
if [ "$rc" != 0 ]; then
	echo "::error::$pin exited $rc: it aborted before scoring mutants (its output is above)"
	fail=1
fi
if [ "$total" -eq 0 ]; then
	echo "::error::mutmut listed no mutants of $module"
	fail=1
fi
if [ "$unchecked" != 0 ]; then
	echo "::error::$unchecked of $total mutants of $module were never checked"
	fail=1
fi
if [ "$killed" -eq 0 ]; then
	echo "::error::no mutant of $module was killed"
	fail=1
fi
# Negative control. The run was restricted to $module, so every other module's
# mutants must read "not checked": proof that this output CAN say so, and that
# the zero above is a measurement, not a pattern that never matches.
if [ "$elsewhere" -eq 0 ]; then
	echo "::error::no mutant outside $module reads 'not checked', so the not-checked count above proves nothing"
	fail=1
fi
exit "$fail"
