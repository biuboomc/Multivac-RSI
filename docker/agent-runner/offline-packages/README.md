# offline-packages

This directory is empty on purpose, and every build of `Dockerfile.tools` copies it.

That recipe adds `ssh`, `ssh-keygen` and `rsync` to a pinned agent-runner, which is what
`multivac-rsi ssh` and `multivac-rsi layer ssh` exec. By default it installs them from a package
mirror, which is what the build command in its header does and what anybody rebuilding the image
should use. `--build-arg OFFLINE=1` installs them from this directory instead and runs no apt.
Docker cannot make a `COPY` conditional, so the directory has to exist for both paths; the recipe
removes it again in the same `RUN`, and neither path ships it in the image.

Use the offline path only where the networked one cannot work. One deployment's egress proxy could
not deliver large apt archives: a fetch failed, apt retried it, and the retry drove the builder
past a 3 GiB memory cap.

To fill it, on a machine that can reach a Debian source, resolved against the runner this layer
will be installed into:

    apt-get install -y --no-install-recommends --print-uris openssh-client rsync

gives a URL, filename, size and hash per archive -- the size and hash are the ones that source's
index declares. Fetch each, verify both, and put the `.deb` files here. Twelve archives, about
2.3 MB in all, when this was written. The build refuses if it finds none, rather than produce a
runner whose Agent cannot exec ssh. Do not commit the archives: they are a property of one
machine's apt state, not of this repository, and `.gitignore` keeps everything here but this
README out.
