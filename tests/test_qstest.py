import unittest
import warnings

import networkx as nx
import numpy as np

import cpnet


def planted_core_periphery(seed, n_core=30, n_peri=120, p_cc=1.0, p_cp=0.5, p_pp=0.0):
    """Network with one core (nodes 0..n_core-1) and a periphery."""
    rng = np.random.default_rng(seed)
    n = n_core + n_peri
    G = nx.Graph()
    G.add_nodes_from(range(n))
    for i in range(n):
        for j in range(i + 1, n):
            if j < n_core:
                p = p_cc
            elif i < n_core:
                p = p_cp
            else:
                p = p_pp
            if rng.random() < p:
                G.add_edge(i, j)
    return G


class TestQSTest(unittest.TestCase):
    def detect(self, G):
        model = cpnet.KM_config()
        model.detect(G)
        return model, model.get_pair_id(), model.get_coreness()

    def test_planted_structure_is_significant(self):
        G = planted_core_periphery(seed=0)
        model, c, x = self.detect(G)
        _, _, significant, p_values = cpnet.qstest(c, x, G, model, num_of_rand_net=100)
        self.assertTrue(any(significant))
        self.assertLess(min(p_values), 0.05)

    def test_random_graph_is_not_significant(self):
        # Under the null, p-values are uniform; use a strict level to avoid flaky tests.
        G = nx.gnp_random_graph(120, 0.1, seed=0)
        model, c, x = self.detect(G)
        _, _, significant, _ = cpnet.qstest(
            c, x, G, model, significance_level=0.001, num_of_rand_net=100
        )
        self.assertFalse(any(significant))

    def test_insignificant_pairs_are_masked(self):
        G = nx.gnp_random_graph(120, 0.1, seed=0)
        model, c, x = self.detect(G)
        sig_c, sig_x, significant, _ = cpnet.qstest(
            c, x, G, model, significance_level=0.001, num_of_rand_net=50
        )
        self.assertFalse(any(significant))
        self.assertTrue(all(v is None for v in sig_c.values()))
        self.assertTrue(all(v is None for v in sig_x.values()))

    def test_algorithm_state_is_kept(self):
        G = planted_core_periphery(seed=1)
        model, c, x = self.detect(G)
        cpnet.qstest(c, x, G, model, num_of_rand_net=10)
        self.assertEqual(model.get_pair_id(), c)
        self.assertEqual(model.get_coreness(), x)

    def test_parallel(self):
        G = planted_core_periphery(seed=0)
        model, c, x = self.detect(G)
        _, _, significant, p_values = cpnet.qstest(
            c, x, G, model, num_of_rand_net=20, n_jobs=2
        )
        self.assertEqual(len(significant), len(p_values))

    def test_num_of_thread_is_deprecated(self):
        G = planted_core_periphery(seed=0)
        model, c, x = self.detect(G)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            cpnet.qstest(c, x, G, model, num_of_rand_net=5, num_of_thread=1)
        self.assertTrue(any(issubclass(d.category, DeprecationWarning) for d in w))

    def test_precomputed_samples(self):
        G = planted_core_periphery(seed=0)
        model, c, x = self.detect(G)
        rng = np.random.default_rng(0)
        q_tilde = rng.normal(0.0, 0.01, 200)
        s_tilde = rng.normal(100, 5, 200)
        _, _, _, p_values = cpnet.qstest(
            c, x, G, model, q_tilde=q_tilde, s_tilde=s_tilde
        )
        self.assertEqual(len(p_values), len(set(c.values())))


if __name__ == "__main__":
    unittest.main()
