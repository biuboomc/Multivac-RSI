#!/bin/sh
# Point this checkout's git at the hooks the repository ships.
#
# One git config entry, and `git config --unset core.hooksPath` undoes it.
#
#   scripts/install_git_hooks.sh            core.hooksPath = scripts/hooks
#   scripts/install_git_hooks.sh --vendor   core.hooksPath = <git-common-dir>/site-hooks/hooks
#
# --vendor is for a repository that has worktrees. core.hooksPath lives in the
# one config every worktree shares, and a relative value resolves inside each
# worktree separately -- so a worktree whose branch predates the hook has no
# hook at all, which is the branch that most needs one. Measured on this
# deployment's control host: 13 checkouts of one repository, one shared config
# already naming scripts/hooks, and 7 of the 13 on a branch that does not carry
# the file, hence no pre-push check on any push from them.
#
# --vendor copies the hook and the check it runs to a directory inside the
# common git dir -- outside every branch -- and names it absolutely, so all
# worktrees run it whatever they have checked out. The copy keeps the in-tree
# layout (hooks/pre-push beside site_leak_check.py) because the hook looks for
# the check beside itself when the branch does not have one. A copy is a copy:
# re-run this after changing either file. <git-common-dir>/site-hooks/SOURCE
# records the commit it was taken from.
set -e
vendor=no
case "$1" in
    --vendor) vendor=yes ;;
    "") ;;
    *) echo "usage: $0 [--vendor]" >&2; exit 2 ;;
esac
root=$(git rev-parse --show-toplevel)
hooks="$root/scripts/hooks"
[ -d "$hooks" ] || { echo "no $hooks in this checkout" >&2; exit 1; }
chmod +x "$hooks"/* 2>/dev/null || true
before=$(git -C "$root" config --get core.hooksPath || echo "(unset)")
if [ "$vendor" = yes ]; then
    check="$root/scripts/site_leak_check.py"
    [ -f "$check" ] || { echo "no $check in this checkout" >&2; exit 1; }
    common=$(cd "$root" && cd "$(git rev-parse --git-common-dir)" && pwd)
    target="$common/site-hooks"
    mkdir -p "$target/hooks"
    cp "$hooks"/* "$target/hooks/"
    chmod +x "$target/hooks"/*
    cp "$check" "$target/site_leak_check.py"
    printf 'copied from %s (%s) at %s\n' "$root" "$(git -C "$root" rev-parse HEAD)" \
        "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" > "$target/SOURCE"
    git -C "$root" config core.hooksPath "$target/hooks"
else
    git -C "$root" config core.hooksPath scripts/hooks
fi
after=$(git -C "$root" config --get core.hooksPath)
echo "core.hooksPath: $before -> $after"
echo "git will run: $(git -C "$root" rev-parse --git-path hooks/pre-push)"
echo "installed: $(ls "$hooks" | tr '\n' ' ')"
