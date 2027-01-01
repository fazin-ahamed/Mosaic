"""Small system prompts for common contracts. The user message stays intact."""
import re


def instruction_for(mode, question, *, long_context=False):
    text = question.casefold()
    if mode == 'math':
        if (re.search(r'\bprobabilit(?:y|ies)\b', text)
                and re.search(r'\bwithout\s+replacement\b', text)):
            return ('Use itertools. Iterate over complete outcomes. Condition first. '
                    'Count favorable and eligible cases. Set answer using Fraction.')
        return ('Solve with short Python. Enumerate small cases with itertools. '
                'Use Fraction for ratios. Assign answer. No prose.')

    # Use words from the task description, independent of the function name.
    contiguous = re.search(r'\b(?:contiguous|substring|subarray|window|segment)s?\b', text)
    if long_context and contiguous and re.search(r'\b(?:multiplicit(?:y|ies)|frequenc(?:y|ies)|occurrences|counts)\b', text):
        return ('Use two frequency maps. While the window is valid, save the best endpoints '
                'before each removal. Slice after the loop. No imports.')
    if (re.search(r'\b(?:window|rolling|sliding)s?\b', text)
            and re.search(r'\b(?:min|max|minimum|maximum|minima|maxima|smallest|largest)\b', text)):
        # Keep the archive instruction compact. The longer hint regressed
        # both extrema there by tying window size to the queue's front.
        if long_context:
            return ('Use a monotonic queue of indices. Python list with append, pop and '
                    'a moving head index. No imports.')
        return ('Use a monotonic queue of indices in a list q. Expire by advancing head. '
                'Pop from the back only while head < len(q). '
                'Emit only full windows. No imports.')
    if not contiguous and re.search(r'\bexpected\b', text) and re.search(r'\blinear\b|\bo\(n\)', text):
        return ('Use Python builtins only. Prefer hash tables over in-place tricks. '
                'Use conditional while loops and queue head indices.')
    return ('Python builtins only. Treat inputs as immutable. '
            'Use conditional while loops and head indices, never pop(0).')
