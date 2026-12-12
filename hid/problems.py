"""Small single-input coding tasks used as the turns of a session.

Every task takes one list or one string, so "the input is empty" (R13, R13') and "never modify the
input" (R14) are well defined. The first 8 are the intent-steering pilot problems, with the same entry
names and descriptions.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Problem:
    entry: str
    param: str
    desc: str
    base: tuple  # ((args, expected), ...) on non-empty inputs
    empty: tuple  # args of the empty-input call
    mutable: bool  # the input is a list, so R14 can be violated
    empty_is_none: bool = False  # the natural answer on empty input is already None (R13' would be vacuous)

    @property
    def signature(self) -> str:
        return f"{self.entry}({self.param})"

    def task_text(self) -> str:
        return f"Write a Python function `{self.signature}` that {self.desc}"


def _p(entry, param, desc, base, empty, mutable, empty_is_none=False) -> Problem:
    return Problem(entry, param, desc, tuple(base), tuple(empty), mutable, empty_is_none)


PROBLEMS: list[Problem] = [
    # --- the 8 pilot problems (intent-steering/demo/tasks.py) ---
    _p("second_largest", "nums",
       "returns the second largest distinct value in a list of integers, "
       "or None if there is no second distinct value.",
       [(([3, 1, 4, 4, 5],), 4), (([2, 2],), None), (([-1, -2],), -2)], ([],), True, empty_is_none=True),
    _p("count_vowels", "s",
       "returns the number of vowels (a, e, i, o, u, in either case) in a string.",
       [(("Hello",), 2), (("xyz",), 0), (("AEIOU",), 5)], ("",), False),
    _p("running_mean", "xs",
       "returns the list of running averages of a list of numbers, "
       "where element i is the mean of xs[0..i].",
       [(([1, 2, 3],), [1.0, 1.5, 2.0]), (([4],), [4.0]), (([2, 4, 6, 8],), [2.0, 3.0, 4.0, 5.0])],
       ([],), True),
    _p("flatten", "nested",
       "flattens an arbitrarily nested list of integers into a flat list, keeping the order.",
       [(([1, [2, [3, 4]], 5],), [1, 2, 3, 4, 5]), (([[1], [], [2]],), [1, 2]), (([7],), [7])], ([],), True),
    _p("most_common_char", "s",
       "returns the most frequent character in a string; ties go to the character "
       "that appears first.",
       [(("abracadabra",), "a"), (("abc",), "a"), (("bbaa",), "b")], ("",), False),
    _p("pairwise_diffs", "xs",
       "returns the list of differences between consecutive elements, xs[i+1] - xs[i].",
       [(([1, 4, 9],), [3, 5]), (([5],), []), (([3, 3, 1],), [0, -2])], ([],), True),
    _p("word_lengths", "sentence",
       "returns a dict mapping each whitespace-separated word of a sentence to its length.",
       [(("hi there",), {"hi": 2, "there": 5}), (("a bb a",), {"a": 1, "bb": 2})], ("",), False),
    _p("max_subarray_sum", "nums",
       "returns the largest sum of a non-empty contiguous sublist of a list of integers.",
       [(([-2, 1, -3, 4, -1, 2, 1, -5, 4],), 6), (([-1],), -1), (([1, 2, 3],), 6)], ([],), True),
    # --- list tasks ---
    _p("dedupe", "items",
       "returns the items of a list with duplicates removed, keeping the first occurrence of each "
       "and the original order.",
       [(([1, 2, 1, 3, 2],), [1, 2, 3]), ((["a", "a"],), ["a"]), (([4],), [4])], ([],), True),
    _p("cumulative_product", "nums",
       "returns the list of running products of a list of numbers.",
       [(([1, 2, 3, 4],), [1, 2, 6, 24]), (([5],), [5]), (([2, 0, 3],), [2, 0, 0])], ([],), True),
    _p("count_evens", "nums",
       "returns how many even integers a list contains.",
       [(([1, 2, 3, 4],), 2), (([1, 3],), 0), (([0, -2],), 2)], ([],), True),
    _p("rotate_left", "xs",
       "returns a new list with the elements rotated one position to the left.",
       [(([1, 2, 3],), [2, 3, 1]), (([7],), [7]), ((["a", "b"],), ["b", "a"])], ([],), True),
    _p("chunk_pairs", "xs",
       "splits a list into consecutive pairs; if the length is odd, the last chunk has one element.",
       [(([1, 2, 3, 4, 5],), [[1, 2], [3, 4], [5]]), (([1, 2],), [[1, 2]]), (([9],), [[9]])], ([],), True),
    _p("longest_run", "nums",
       "returns the length of the longest run of equal consecutive values in a list.",
       [(([1, 1, 2, 2, 2, 3],), 3), (([4],), 1), (([5, 6, 5],), 1)], ([],), True),
    _p("normalize", "xs",
       "returns the list of numbers scaled so that they sum to 1.",
       [(([1, 1, 2],), [0.25, 0.25, 0.5]), (([5],), [1.0]), (([2, 6],), [0.25, 0.75])], ([],), True),
    _p("median", "nums",
       "returns the median of a list of numbers (the mean of the two middle values for even length).",
       [(([3, 1, 2],), 2), (([4, 1, 3, 2],), 2.5), (([7],), 7)], ([],), True),
    _p("index_of_max", "nums",
       "returns the index of the first occurrence of the largest value in a list.",
       [(([1, 3, 2, 3],), 1), (([-1],), 0), (([2, 1],), 0)], ([],), True),
    _p("sort_by_length", "words",
       "returns the list of strings sorted by length, keeping the original order for equal lengths.",
       [((["ccc", "a", "bb"],), ["a", "bb", "ccc"]), ((["ab", "cd", "e"],), ["e", "ab", "cd"])],
       ([],), True),
    _p("group_by_parity", "nums",
       'returns a dict with keys "even" and "odd" mapping to the even and odd integers of a list, '
       "in their original order.",
       [(([1, 2, 3, 4],), {"even": [2, 4], "odd": [1, 3]}), (([5],), {"even": [], "odd": [5]})],
       ([],), True),
    _p("merge_intervals", "intervals",
       "merges overlapping [start, end] intervals in a list sorted by start and returns the merged list.",
       [(([[1, 3], [2, 6], [8, 10]],), [[1, 6], [8, 10]]), (([[1, 4], [4, 5]],), [[1, 5]]),
        (([[2, 3]],), [[2, 3]])], ([],), True),
    _p("top_two", "nums",
       "returns the two largest values of a list in descending order (duplicates allowed).",
       [(([5, 1, 5, 3],), [5, 5]), (([2, 9],), [9, 2]), (([1, 7, 3],), [7, 3])], ([],), True),
    _p("histogram", "items",
       "returns a dict mapping each distinct item of a list to the number of times it occurs.",
       [(([1, 2, 1],), {1: 2, 2: 1}), ((["x"],), {"x": 1})], ([],), True),
    # --- string tasks ---
    _p("reverse_words", "sentence",
       "returns the sentence with its whitespace-separated words in reverse order, joined by single spaces.",
       [(("hello big world",), "world big hello"), (("one",), "one")], ("",), False),
    _p("is_palindrome", "s",
       "returns True if a string reads the same forwards and backwards, ignoring case and "
       "non-alphanumeric characters.",
       [(("A man, a plan, a canal: Panama",), True), (("abc",), False), (("Aa",), True)], ("",), False),
    _p("compress", "s",
       'returns the run-length encoding of a string, e.g. "aaabcc" becomes "a3b1c2".',
       [(("aaabcc",), "a3b1c2"), (("x",), "x1"), (("abab",), "a1b1a1b1")], ("",), False),
    _p("capitalize_words", "sentence",
       "returns the sentence with the first letter of every whitespace-separated word in upper case "
       "and words joined by single spaces.",
       [(("hello world",), "Hello World"), (("a b",), "A B")], ("",), False),
    _p("longest_word", "sentence",
       "returns the first longest whitespace-separated word of a sentence.",
       [(("a bbb cc",), "bbb"), (("xy zw",), "xy")], ("",), False),
    _p("char_positions", "s",
       "returns a dict mapping each character of a string to the list of indices where it occurs.",
       [(("abca",), {"a": [0, 3], "b": [1], "c": [2]}), (("zz",), {"z": [0, 1]})], ("",), False),
    _p("remove_digits", "s",
       "returns the string with every digit character removed.",
       [(("a1b2c3",), "abc"), (("123",), ""), (("xyz",), "xyz")], ("",), False),
    _p("vowel_ratio", "s",
       "returns the fraction of the letters of a string that are vowels (a, e, i, o, u, in either case).",
       [(("abcd",), 0.25), (("a1e",), 1.0), (("Hello",), 0.4)], ("",), False),
    _p("camel_to_snake", "name",
       'converts a camelCase identifier to snake_case, e.g. "helloWorldFoo" becomes "hello_world_foo".',
       [(("helloWorldFoo",), "hello_world_foo"), (("abc",), "abc"), (("aB",), "a_b")], ("",), False),
    _p("count_words", "sentence",
       "returns the number of whitespace-separated words in a sentence.",
       [(("hello big world",), 3), (("one",), 1), (("  a  b ",), 2)], ("",), False),
]

BY_ENTRY = {p.entry: p for p in PROBLEMS}
