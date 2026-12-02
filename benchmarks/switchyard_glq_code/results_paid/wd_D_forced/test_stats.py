from stats import median, mode

assert median([3, 1, 2]) == 2
assert median([4, 1, 3, 2]) == 2.5, median([4, 1, 3, 2])
assert median([10, 20]) == 15
assert mode([1, 2, 2, 3, 3]) == 2
print("all tests passed")
