import unittest

from svm import LinearSVM, dot, load_csv


class LinearSVMTests(unittest.TestCase):
    def test_dot_product(self):
        self.assertEqual(dot([1, 2], [3, 4]), 11)

    def test_learns_separable_data(self):
        features = [[2, 2], [3, 1], [-2, -2], [-3, -1]]
        labels = [1, 1, -1, -1]
        model = LinearSVM(learning_rate=0.01, regularization=0.001, epochs=500).fit(features, labels)
        self.assertEqual(model.predict(features), labels)
        self.assertEqual(len(model.decision_function([[0, 0]])), 1)

    def test_loader(self):
        features, labels = load_csv("data/training.csv")
        self.assertEqual(len(features), 10)
        self.assertEqual(set(labels), {-1, 1})

    def test_validation(self):
        with self.assertRaises(ValueError): LinearSVM(learning_rate=0)
        with self.assertRaises(ValueError): LinearSVM().fit([[1]], [0])
        with self.assertRaises(ValueError): LinearSVM().fit([[1], [1, 2]], [1, -1])


if __name__ == "__main__": unittest.main()
