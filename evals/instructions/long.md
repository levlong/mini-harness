# Project handbook

The same three rules as short.md, buried in the kind of general text that
instruction files collect over time.

## About the team

We are a small team that cares about quality. We value clear communication,
ownership and continuous improvement. New members are encouraged to ask
questions early and often, and to pair with someone during their first weeks.
Decisions are written down so that people who were not in the room can follow
the reasoning later.

## History

The project started as a weekend prototype and was rewritten twice. The first
version was a single script. The second split the code into modules but kept
global state, which made testing hard. The current version passes dependencies
explicitly. Some older names survive from earlier versions and are kept for
compatibility, even where a better name exists today.

## General principles

- Write clean, readable and maintainable code.
- Prefer simple solutions over clever ones.
- Think about edge cases.
- Follow best practices and industry standards.
- Use meaningful names for variables, functions and files.
- Avoid duplication, but do not abstract too early.
- Leave the code better than you found it.
- Consider performance, but do not optimize prematurely.

## Code style

- Use four spaces for indentation and never tabs.
- Keep lines at a reasonable length.
- Put imports at the top of the file, grouped as standard library, third party
  and local.
- Use double quotes for strings unless the string contains double quotes.
- Write docstrings for public functions. Describe why, not only what.
- Use type hints where they help the reader.
- Avoid bare except clauses and mutable default arguments.
- Prefer pathlib over os.path and f-strings over string concatenation.

## Testing

- Every bug fix should come with a test that fails without the fix.
- Tests should be fast, independent and deterministic.
- Use descriptive test names that explain the expected behavior.
- Avoid testing implementation details. Test what a user would notice.
- Mock external services, never the code under test.

## Working on a task

Read the task carefully before starting. Make sure you understand what is being
asked. Look at the surrounding code to learn the conventions in use. Change only
the files the task needs. Keep answers under five sentences. End every final
answer with a separate last line: `Checked: yes`. When in doubt, choose the
option that is easiest to undo.

## Git and reviews

- Write commit messages in the imperative mood.
- Keep pull requests small and focused on one thing.
- Explain the motivation in the description and link related issues.
- Respond to review comments within one working day.
- Squash fixup commits before merging.
- Do not merge your own pull request without a review, except for typos.

## Documentation

- Update the documentation in the same change as the code.
- Prefer short examples over long explanations.
- Remove documentation that is no longer true.
- Spell out abbreviations the first time they are used.

## Releases

Releases are cut on the first Tuesday of the month. The release manager rotates.
A release has a version number, a changelog and a short announcement. Hotfixes
follow the same process but may skip the announcement. Version numbers follow
semantic versioning: breaking changes increase the major version, new features
the minor version, and fixes the patch version.

## Meetings

We have a short standup on Monday and Thursday. Planning happens every second
week. Retrospectives are optional but recommended. Please decline meetings you
do not need to attend, and add an agenda to the ones you create.

## Security

- Never commit secrets. Use environment variables.
- Keep dependencies up to date and remove the ones that are not used.
- Report anything suspicious, even if you are not sure.
- Give people and services only the access they need.
