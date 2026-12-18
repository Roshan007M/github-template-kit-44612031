# Prompt 03: Java Coding and Debugging Assistant

## Objective
Request a Java solution, explanation and test cases for a common programming problem.

## Before
`Write Java code for Two Sum.`

## After
```text
ROLE: You are a Java programming tutor.
TASK: Solve the Two Sum array problem.
PROBLEM: Given an integer array nums and an integer target, return the indices of two different elements whose values add up to target. Assume exactly one valid answer exists. Do not use the same element twice.
CONSTRAINTS:
- Use Java and provide a LeetCode-compatible class Solution.
- Prefer an efficient HashMap approach.
- Explain the algorithm in beginner-friendly steps.
- State time and space complexity.
- Include a small example walkthrough and test cases.
- Do not change the required method signature.
OUTPUT: Complete code, explanation, complexity and test cases.
```

## Sample AI output
```java
import java.util.HashMap;
import java.util.Map;

class Solution {
    public int[] twoSum(int[] nums, int target) {
        Map<Integer, Integer> seen = new HashMap<>();

        for (int i = 0; i < nums.length; i++) {
            int needed = target - nums[i];

            if (seen.containsKey(needed)) {
                return new int[] { seen.get(needed), i };
            }

            seen.put(nums[i], i);
        }

        return new int[0];
    }
}
```

The map stores each number and its index. For each current number, the algorithm checks whether the required complement has already been seen. If so, it returns both indices; otherwise, it stores the current number.

**Complexity:** Expected time O(n), space O(n).

| Input | Expected output |
|---|---|
| `[2, 7, 11, 15]`, target `9` | `[0, 1]` |
| `[3, 2, 4]`, target `6` | `[1, 2]` |
| `[3, 3]`, target `6` | `[0, 1]` |

## Self-evaluation
**9/10.** The prompt preserves the problem requirements and requests code, explanation and edge cases. Compile and test the code in the target environment.

## What improved
The revised prompt supplies the problem statement, language, interface, expected approach and deliverables.

## Verification
Run the code against the listed cases and the platform test suite before submission.
