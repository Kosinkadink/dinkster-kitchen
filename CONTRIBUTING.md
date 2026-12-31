# Contributing to Dinkster Kitchen

Follow the [source build instructions](README.md#from-source) in a separate
environment. Run the [tests](README.md#testing) for the backends you change.

## Syncing the fork

For maintainers bringing in upstream changes, add the remote once, then fetch
and merge on a working branch:

```bash
git remote add upstream https://github.com/Comfy-Org/comfy-kitchen.git
git fetch upstream
git merge upstream/main
```

Preserve the fork's package name, version, project URLs and workflow gates.
Check new imports and environment variables for `comfy_kitchen` and
`COMFY_KITCHEN` references that need the `dinkster_kitchen` and
`DINKSTER_KITCHEN` names. Rebuild and run the tests after resolving conflicts.

## License

By contributing to Dinkster Kitchen, you agree that your contributions will be licensed under the Apache License 2.0. See the [LICENSE](LICENSE) file for details.

## Developer Certificate of Origin (DCO)

All contributions to this project must be accompanied by a Developer Certificate of Origin (DCO) sign-off. This certifies that you have the right to submit your contribution and agree to the terms below.

### Developer Certificate of Origin

```
Developer Certificate of Origin
Version 1.1

Copyright (C) 2004, 2006 The Linux Foundation and its contributors.

Everyone is permitted to copy and distribute verbatim copies of this
license document, but changing it is not allowed.


Developer's Certificate of Origin 1.1

By making a contribution to this project, I certify that:

(a) The contribution was created in whole or in part by me and I
    have the right to submit it under the open source license
    indicated in the file; or

(b) The contribution is based upon previous work that, to the best
    of my knowledge, is covered under an appropriate open source
    license and I have the right under that license to submit that
    work with modifications, whether created in whole or in part
    by me, under the same open source license (unless I am
    permitted to submit under a different license), as indicated
    in the file; or

(c) The contribution was provided directly to me by some other
    person who certified (a), (b) or (c) and I have not modified
    it.

(d) I understand and agree that this project and the contribution
    are public and that a record of the contribution (including all
    personal information I submit with it, including my sign-off) is
    maintained indefinitely and may be redistributed consistent with
    this project or the open source license(s) involved.
```
