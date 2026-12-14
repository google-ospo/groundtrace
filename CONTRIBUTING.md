# How to Contribute

We'd love to accept your patches and contributions to this project. There are
just a few small guidelines you need to follow.

## Contributor License Agreement

Contributions to this project must be accompanied by a
[Contributor License Agreement](https://cla.developers.google.com/about) (CLA).
You (or your employer) retain the copyright to your contribution; this simply
gives us permission to use and redistribute your contributions as part of the
project.

If you or your current employer have already signed the Google CLA (even if it
was for a different project), you probably don't need to do it again.

Visit <https://cla.developers.google.com/> to see your current agreements or to
sign a new one.

## Community Guidelines

This project follows
[Google's Open Source Community Guidelines](https://opensource.google/conduct/).

## Contribution Process

### Code Reviews

All submissions, including submissions by project members, require review. We
use GitHub pull requests for this purpose. Consult
[GitHub Help](https://docs.github.com/en/pull-requests/collaborating-with-pull-requests/proposing-changes-to-your-work-with-pull-requests/about-pull-requests)
for more information on using pull requests.

### Development and Testing

1. Clone the repository and install in editable mode:
   ```bash
   git clone https://github.com/google-ospo/groundtrace.git
   cd groundtrace
   pip install -e ".[dev]"
   ```

2. Run the unit test suite:
   ```bash
   python3 -m unittest discover -s tests -v
   ```

3. Ensure all new code includes unit test coverage, Apache 2.0 license headers,
   and conforms to standard Python code style (PEP 8).
