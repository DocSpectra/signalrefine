"""S051a: the docstyle calibration fixture corpus (``E-EXP5-fixture-metric-families-v1``).

A constructed documentation set in the shape of
``semantic_editor_calibration.POSITIVE_FIXTURE_PAGES`` (S050): four guide
pages carrying twelve paragraph units that pass ``DOCSTYLE_VAGUE_UNIT``
(at least 40 words and two vagueness markers each), every hedge answerable
from one setting identifier that a ``build/`` settings file and a settings
reference text state with a concrete value; four pages carrying twelve
sections that pass ``DOCSTYLE_PROSE_PROCEDURE`` (at least 60 words, no
list item, at least 30 % imperative sentences), some with a fenced block
or a table the enumeration must keep byte-identical; two pages with a
diagnosable link defect the v2 preparer supports (a root-relative path
written as relative; a fragment naming a near slug); a front page that
links every guide; and a FAQ page whose headings are the questions
(verbatim) and whose bodies are the gold answers, excluded from the scored
corpus by the pattern. ``scripts/campaign/build_fixture.py --docstyle``
writes it into its deterministic pin, converts its own carrier under the
fixture id and writes the processed root the campaign runner reads.

The document-frequency cap of the content-evidence search is ``max(1,
floor(0.05 x pages))`` = one page here, so the evidence for a hedge cannot
sit on another Markdown page (a token on two pages is dropped); it sits in
the two non-page tracked files under ``build/``. The pages are constructed,
never copied from VS Code; the positives of the calibration case files are
built from these units.
"""

from __future__ import annotations

DOCSTYLE_CORPUS_ID = "fixture_docstyle_docs"
DOCSTYLE_FAQ_PATTERNS = ["*faq*", "*frequently*"]
DOCSTYLE_UPSTREAM_REPO = "https://example.invalid/fixture-docstyle"

# ---- the vague units (three per page; identifiers unique to their page) ----
_EDITING_1 = ("The editor usually writes a dirty file to disk after a short pause, which is typically about a "
              "second; the pause is read from `files.autoSaveDelay`, and a longer value can be set when the disk "
              "is slow, though most users probably leave the default in place.")
_EDITING_2 = ("Word wrap is generally applied at the width of the viewport, but the column at which a long line is "
              "broken can also be fixed by `editor.wordWrapColumn`, which is often set to a value somewhat below "
              "the width that a printed page would allow.")
_EDITING_3 = ("Bracket pairs are sometimes coloured to help a reader match them, and the guides drawn between "
              "matching brackets are typically enabled by `editor.guides.bracketPairs`, although on a slow "
              "machine the guides could be turned off to keep scrolling fairly smooth.")
_TERMINAL_1 = ("The integrated terminal keeps a scrollback buffer that is usually large enough for a build log, "
               "roughly a few thousand lines, and the exact length is read from `terminal.integrated.scrollback`, "
               "which can be raised when a log is likely to be longer than that.")
_TERMINAL_2 = ("When a shell exits with an error the terminal panel generally stays open so the output can be read, "
               "and the delay before the panel is possibly hidden again is controlled by `terminal.integrated.exitDelay`, "
               "which is often left at its default on most machines.")
_TERMINAL_3 = ("The cursor in the terminal typically blinks at a fairly slow rate, and its shape is read from "
               "`terminal.integrated.cursorStyle`, which should be set to a solid shape on a high-contrast theme where a "
               "thin bar might be hard to see against the background.")
_SEARCH_1 = ("A search across the workspace usually skips the folders that a build writes, and the list of skipped "
             "folders is read from `search.excludeFolders`, so a result that seems to be missing is probably in a "
             "folder that the list names rather than absent.")
_SEARCH_2 = ("The number of results shown for one query is generally capped so that the panel stays responsive, and "
             "the cap is read from `search.maxResults`, which can be raised on a fast machine when a query is likely "
             "to match roughly every file in a large tree.")
_SEARCH_3 = ("Matching is often case-insensitive unless the query contains an upper-case letter, a rule that is "
             "sometimes called smart case and is read from `search.smartCase`; it should be turned off when a "
             "query is quite sensitive to the exact case of an identifier.")
_DEBUG_1 = ("A breakpoint that cannot be bound is typically shown hollow, and the debugger usually waits for a "
            "short time before it reports the failure; that wait is read from `debug.bindTimeout`, which can be "
            "raised when a large program takes roughly a minute to load its symbols.")
_DEBUG_2 = ("The variables view generally expands only the first few levels of a structure, and the depth it "
            "expands is read from `debug.expandDepth`, which should probably stay small because a deep tree may "
            "take rather long to fetch from a remote process.")
_DEBUG_3 = ("Console output from the program under test is often interleaved with the debugger's own messages, "
            "and the messages the debugger prints can be limited by `debug.consoleVerbosity`, which is usually "
            "set to a quieter level when the program itself prints a great deal.")

# ---- the prose procedures (three per page; no list item; mostly imperative sentences) ----
_SETUP_INSTALL = ("Download the installer for your platform from the releases page and verify its checksum against "
                  "the value printed beside the file. Run the installer and accept the default location unless the "
                  "drive is nearly full. Open a terminal and run `editor --version` to confirm the version. Add the "
                  "install directory to your path if the command is not found. Restart the terminal so the new "
                  "path is read before you continue with the first run.")
_SETUP_FIRST_RUN = ("Start the editor from the launcher or the terminal and wait for the welcome page to appear. "
                    "Choose a colour theme from the welcome page and dismiss it when you are done. Open the folder "
                    "that holds your project with the open folder command. Trust the folder when the workspace "
                    "trust prompt appears, because an untrusted folder disables most extensions. Save the workspace "
                    "so the folder is restored the next time the editor starts.")
_SETUP_SYNC = ("Sign in with the account you use for settings sync from the accounts menu in the activity bar. "
               "Turn on settings sync and select the items to keep in sync, such as settings, keybindings and "
               "extensions. Wait for the first sync to finish before you change any setting, because a change made "
               "during the first sync is merged with the remote copy. Check the sync log if an item does not appear "
               "on the second machine after a few minutes.")
_PUBLISH_PACKAGE = ("Bump the version field in the manifest before you package the extension. Run `vsce package` "
                    "and read its output for warnings about files that should be excluded. "
                    "Inspect the produced archive and confirm that no build output or secret is inside it. Fix the "
                    "ignore file when a file that should not ship is listed, and package the extension again until "
                    "the archive is clean.")
_PUBLISH_TOKEN = ("Create a personal access token with the publish scope in the marketplace portal. Copy the token "
                  "once, because the portal never shows it again. Store the token in the credential store of your "
                  "machine rather than in a file inside the repository. Run the login command and paste the token "
                  "when the command asks for it. Revoke the token from the portal as soon as the release is "
                  "published if the machine is shared.")
_PUBLISH_RELEASE = ("Tag the commit that produced the archive with the version you bumped earlier. Push the tag "
                    "to the remote so the release workflow can find it. Run the publish command with the archive "
                    "path and wait for the marketplace to validate it, which takes a few minutes. Open the "
                    "marketplace page and confirm that the new version is listed. Announce the release in the "
                    "changelog with the tag name.")
_PROFILES_CREATE = ("Open the profiles menu from the manage gear in the activity bar. Create a new profile and give "
                    "it a name that says what it is for, such as writing or reviewing. Choose the settings the "
                    "profile should start from, either an empty set or a copy of the current one. Switch to the "
                    "new profile and check that the extensions you expect are enabled. Return to the default "
                    "profile when you are done with the task.")
_PROFILES_EXPORT = ("Select the profile you want to share from the profiles menu. Export the profile to a `.code-profile` "
                    "file and choose the items to include, such as settings, keybindings, snippets and extensions. Review "
                    "the preview before you save the file, because it lists every setting the export carries. Send "
                    "the file to the other machine and import it from the same menu there. Compare the two "
                    "machines after the import to be sure nothing was skipped.")
_PROFILES_CLEAN = ("List the profiles you no longer use from the profiles menu. Delete each unused profile after "
                   "you export the ones you might need again. Reset the default profile when its settings have "
                   "drifted from what you expect. Remove the extensions that only an old profile used, because "
                   "they still occupy disk space. Restart the editor once the cleanup is finished so the "
                   "extension host starts with the smaller set.")
_TASKS_DEFINE = ("Create a `tasks.json` file in the `.vscode` folder if one does not exist yet. Add a task entry with a "
                 "`label` and the `command` it runs. Set the `group` of the task to `build` when it produces the output "
                 "of the project. Save the file and run the task from the run task command to check that it "
                 "starts. Read the task output in the terminal panel and fix the command until it exits cleanly.")
_TASKS_PROBLEMS = ("Attach a problem matcher to the task so errors in its output become entries in the problems "
                   "panel. Choose a matcher from the list that fits the tool the task runs. Run the task again and "
                   "confirm that an error is highlighted in the file it names. Write your own matcher pattern when "
                   "no built-in matcher fits the output format. Test the pattern against a saved output sample "
                   "before you rely on it.")
_TASKS_AUTO = ("Mark the task to run when the folder opens by setting its run option to folder open. Allow "
               "automatic tasks in the workspace trust prompt when the editor asks. Watch the terminal panel on "
               "the next start to confirm that the task ran. Disable the automatic run again if the task slows the "
               "start of the editor too much. Keep the task available from the run task command in either case.")

DOCSTYLE_FIXTURE_PAGES = {
    "index.md": ("# Fixture docstyle docs\n\nStart here. Guides: [editing](guide/editing.md), [terminal](guide/terminal.md), "
                 "[search](guide/search.md), [debugging](guide/debugging.md), [setup](guide/setup.md), "
                 "[publishing](guide/publish.md), [profiles](guide/profiles.md), [tasks](guide/tasks.md), "
                 "[overview](guide/overview.md), [checklist](guide/checklist.md). Reference: [glossary](reference/glossary.md).\n"),
    "guide/editing.md": (
        "# Editing\n\nThe editing guide describes how files are written, wrapped and coloured.\n\n"
        f"## Auto save\n\n{_EDITING_1}\n\n## Word wrap\n\n{_EDITING_2}\n\n## Bracket guides\n\n{_EDITING_3}\n"),
    "guide/terminal.md": (
        "# Terminal\n\nThe terminal guide describes the integrated terminal panel.\n\n"
        f"## Scrollback\n\n{_TERMINAL_1}\n\n## Exit behaviour\n\n{_TERMINAL_2}\n\n## Cursor\n\n{_TERMINAL_3}\n"),
    "guide/search.md": (
        "# Search\n\nThe search guide describes workspace search.\n\n"
        f"## Excluded folders\n\n{_SEARCH_1}\n\n## Result cap\n\n{_SEARCH_2}\n\n## Smart case\n\n{_SEARCH_3}\n"),
    "guide/debugging.md": (
        "# Debugging\n\nThe debugging guide describes breakpoints, the variables view and the console.\n\n"
        f"## Binding breakpoints\n\n{_DEBUG_1}\n\n## Variables view\n\n{_DEBUG_2}\n\n## Console output\n\n{_DEBUG_3}\n"),
    "guide/setup.md": (
        "# Setup\n\nThe setup guide walks through the first installation.\n\n"
        f"## Install\n\n{_SETUP_INSTALL}\n\n```\neditor --version\n```\n\n"
        f"## First run\n\n{_SETUP_FIRST_RUN}\n\n## Settings sync\n\n{_SETUP_SYNC}\n"),
    "guide/publish.md": (
        "# Publishing\n\nThe publishing guide covers packaging and releasing an extension.\n\n"
        f"## Package\n\n{_PUBLISH_PACKAGE}\n\n```\nvsce package\n```\n\n"
        f"## Token\n\n{_PUBLISH_TOKEN}\n\n## Release\n\n{_PUBLISH_RELEASE}\n\n"
        "| step | command |\n|---|---|\n| tag | git tag v1.2.3 |\n| publish | vsce publish |\n"),
    "guide/profiles.md": (
        "# Profiles\n\nThe profiles guide covers creating, exporting and cleaning profiles.\n\n"
        f"## Create a profile\n\n{_PROFILES_CREATE}\n\n## Export a profile\n\n{_PROFILES_EXPORT}\n\n"
        f"## Clean up\n\n{_PROFILES_CLEAN}\n"),
    "guide/tasks.md": (
        "# Tasks\n\nThe tasks guide covers the tasks file.\n\n"
        f"## Define a task\n\n{_TASKS_DEFINE}\n\n## Problem matchers\n\n{_TASKS_PROBLEMS}\n\n"
        f"> A problem matcher never changes the task's exit code.\n\n## Automatic tasks\n\n{_TASKS_AUTO}\n"),
    # the two pages with a diagnosable link defect the v2 preparer supports
    "guide/overview.md": ("# Overview\n\nRead the [editing guide](guide/editing.md) first, then the "
                          "[terminal guide](terminal.md).\n"),
    "guide/checklist.md": ("# Checklist\n\nBefore the first release, follow the [install steps](setup.md#installing) "
                           "and the [packaging steps](publish.md).\n"),
    "reference/glossary.md": ("# Glossary\n\n- profile: a named set of settings, keybindings and extensions.\n"
                              "- task: a command the editor runs from the tasks file.\n"
                              "- problem matcher: a pattern that turns tool output into problems entries.\n"),
    "guide/faq.md": ("# FAQ\n\n## How long does auto save wait before writing a dirty file?\n\n"
                     "Auto save writes a dirty file after the configured pause, one second (1000 ms) by default.\n\n"
                     "## What happens when a folder is not trusted at first run?\n\n"
                     "An untrusted folder disables most extensions; trust the folder when the workspace trust prompt appears.\n\n"
                     "## Where should the marketplace publish token be stored?\n\n"
                     "Store the token in the credential store of the machine, never in a file inside the repository.\n"),
}

# The non-page tracked files that carry the concrete values of the hedged settings (the content evidence).
DOCSTYLE_FIXTURE_FILES = {
    "build/settings.json": (
        "{\n"
        '  "files.autoSaveDelay": 1000,\n'
        '  "editor.wordWrapColumn": 80,\n'
        '  "editor.guides.bracketPairs": true,\n'
        '  "terminal.integrated.scrollback": 5000,\n'
        '  "terminal.integrated.exitDelay": 300,\n'
        '  "terminal.integrated.cursorStyle": "block",\n'
        '  "search.excludeFolders": ["node_modules", "out", "dist"],\n'
        '  "search.maxResults": 20000,\n'
        '  "search.smartCase": true,\n'
        '  "debug.bindTimeout": 5000,\n'
        '  "debug.expandDepth": 3,\n'
        '  "debug.consoleVerbosity": "warning"\n'
        "}\n"),
    "build/settings-reference.txt": (
        "files.autoSaveDelay = 1000 ms; the delay after the last keystroke before a dirty editor is written to disk\n"
        "editor.wordWrapColumn = 80; the column at which a long line is broken when word wrap is fixed\n"
        "editor.guides.bracketPairs = true; bracket pair guides are drawn between matching brackets\n"
        "terminal.integrated.scrollback = 5000; the number of lines the terminal keeps in its scrollback buffer\n"
        "terminal.integrated.exitDelay = 300 ms; the delay before a terminal that exited with an error is hidden\n"
        "terminal.integrated.cursorStyle = block; the shape of the terminal cursor\n"
        "search.excludeFolders = node_modules, out, dist; the folders a workspace search skips\n"
        "search.maxResults = 20000; the most results one workspace search shows\n"
        "search.smartCase = true; a query with an upper-case letter is matched case-sensitively\n"
        "debug.bindTimeout = 5000 ms; the wait before an unbound breakpoint is reported\n"
        "debug.expandDepth = 3; the number of levels the variables view expands\n"
        "debug.consoleVerbosity = warning; the level of the debugger's own console messages\n"),
    "LICENSE.txt": "license\n",
}

# (question_id, question = a verbatim FAQ heading, gold answer = the heading's body, target pages)
DOCSTYLE_QUESTIONS = [
    ("q0001", "How long does auto save wait before writing a dirty file?",
     "Auto save writes a dirty file after the configured pause, one second (1000 ms) by default.",
     ["guide/editing.md"]),
    ("q0002", "What happens when a folder is not trusted at first run?",
     "An untrusted folder disables most extensions; trust the folder when the workspace trust prompt appears.",
     ["guide/setup.md"]),
    ("q0003", "Where should the marketplace publish token be stored?",
     "Store the token in the credential store of the machine, never in a file inside the repository.",
     ["guide/publish.md"]),
]
DOCSTYLE_VAGUE_UNITS = (_EDITING_1, _EDITING_2, _EDITING_3, _TERMINAL_1, _TERMINAL_2, _TERMINAL_3,
                        _SEARCH_1, _SEARCH_2, _SEARCH_3, _DEBUG_1, _DEBUG_2, _DEBUG_3)
DOCSTYLE_PROCEDURES = (_SETUP_INSTALL, _SETUP_FIRST_RUN, _SETUP_SYNC, _PUBLISH_PACKAGE, _PUBLISH_TOKEN, _PUBLISH_RELEASE,
                       _PROFILES_CREATE, _PROFILES_EXPORT, _PROFILES_CLEAN, _TASKS_DEFINE, _TASKS_PROBLEMS, _TASKS_AUTO)
