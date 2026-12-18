"""Unit and integration tests for the multimodal evaluation surfaces."""

from __future__ import annotations

import unittest
from math import exp, log
from typing import cast

import numpy as np

from code.main import (
    BOS_ID,
    CAPTION_LEN,
    CONTENT_LEN,
    CONTENT_OFFSET,
    CONTENT_VOCAB,
    DEFAULT_EVAL_SEED,
    DEFAULT_LR,
    EOS_ID,
    PAD_ID,
    VQA_HIDDEN,
    VOCAB_SIZE,
    Adam,
    CaptionHead,
    CrossAttentionDecoder,
    ImageProjector,
    MultimodalModel,
    MockCorpus,
    Parameter,
    SmallViT,
    TextEncoder,
    VQAHead,
    _cross_entropy,
    _cross_entropy_and_grad,
    bleu4,
    build_default_model,
    build_eval_suite,
    clip_grad_norm,
    content_patch_indices,
    content_token_indices,
    cosine_similarity_matrix,
    evaluate,
    info_nce_loss_and_grad,
    lm_loss_and_grad,
    make_caption,
    make_mock_corpus,
    patchify,
    recall_at_k,
    render_image,
    train,
    vqa_exact_match,
)


def _small_model() -> MultimodalModel:
    small_vocab = CONTENT_OFFSET + CONTENT_VOCAB
    return MultimodalModel(
        vision_encoder=SmallViT(
            hidden=16,
            heads=2,
            layers=1,
            ff_hidden=32,
            seed=0,
        ),
        image_projector=ImageProjector(16, 32, 16, seed=1),
        text_encoder=TextEncoder(small_vocab, 16, 16, seed=2),
        decoder=CrossAttentionDecoder(
            vocab_size=small_vocab,
            hidden=32,
            heads=4,
            layers=1,
            ff_hidden=64,
            max_seq_len=CAPTION_LEN,
            memory_dim=16,
            seed=3,
        ),
        caption_head=CaptionHead(
            input_dim=16,
            vocab_size=CONTENT_VOCAB,
            hidden=32,
            seed=4,
        ),
        vqa_head=VQAHead(
            joint_dim=16,
            hidden=VQA_HIDDEN,
            answer_vocab=CONTENT_VOCAB,
            question_vocab=CONTENT_LEN,
            seed=5,
        ),
    )


def _noop(_: str) -> None:
    return None


class RecallTests(unittest.TestCase):
    def test_identity_and_reversed_diagonal(self) -> None:
        size = 6
        identity = np.eye(size)
        for k in (1, 3, 6):
            self.assertEqual(recall_at_k(identity, k), 1.0)
            self.assertEqual(
                recall_at_k(identity, k, direction="image_to_text"),
                1.0,
            )
        worst = np.zeros((size, size))
        np.fill_diagonal(worst, -1.0)
        self.assertEqual(recall_at_k(worst, 1), 0.0)
        self.assertEqual(recall_at_k(worst, 2), 0.0)
        self.assertEqual(recall_at_k(worst, size), 1.0)

    def test_directions_can_differ(self) -> None:
        scores = np.array(
            [
                [0.9, 0.0, 0.0],
                [0.8, 0.5, 0.1],
                [0.7, 0.2, 0.6],
            ]
        )
        self.assertAlmostEqual(recall_at_k(scores, 1), 1.0 / 3.0)
        self.assertAlmostEqual(
            recall_at_k(scores, 1, direction="image_to_text"), 1.0
        )

    def test_validation_and_k_upper_bound(self) -> None:
        scores = np.eye(4)
        for k in (0, -1, 5):
            with self.assertRaises(ValueError):
                recall_at_k(scores, k)
        with self.assertRaises(ValueError):
            recall_at_k(np.ones((2, 3)), 1)
        with self.assertRaises(ValueError):
            recall_at_k(np.array([[np.nan]]), 1)
        with self.assertRaises(ValueError):
            recall_at_k(scores, 1, direction="sideways")
        self.assertEqual(recall_at_k(scores, 4), 1.0)


class VQATests(unittest.TestCase):
    def test_fraction_of_exact_matches(self) -> None:
        self.assertEqual(vqa_exact_match([1, 2, 3, 4], [1, 2, 9, 9]), 0.5)
        self.assertEqual(vqa_exact_match([5], [5]), 1.0)
        self.assertEqual(vqa_exact_match([5], [6]), 0.0)

    def test_validation(self) -> None:
        with self.assertRaises(ValueError):
            vqa_exact_match([], [])
        with self.assertRaises(ValueError):
            vqa_exact_match([1, 2], [1])


class BleuTests(unittest.TestCase):
    def test_exact_reference_is_one(self) -> None:
        generated = [1, 2, 3, 4]
        references = [[9, 9, 9, 9], [1, 2, 3, 4]]
        self.assertEqual(bleu4(generated, references), 1.0)

    def test_disjoint_vocabulary_is_zero(self) -> None:
        for smoothing in (True, False):
            self.assertEqual(
                bleu4([1, 2, 3, 4], [[5, 6, 7, 8]], smoothing),
                0.0,
            )

    def test_multi_reference_clipping_and_smoothing(self) -> None:
        score = bleu4([1, 1, 1, 1], [[1, 1, 2, 2]])
        self.assertGreater(score, 0.0)
        self.assertLess(score, 1.0)
        self.assertAlmostEqual(score, 0.408248, places=5)
        smoothed = bleu4([1, 2, 3, 4], [[1, 2, 9, 9]], smoothing=True)
        unsmoothed = bleu4(
            [1, 2, 3, 4], [[1, 2, 9, 9]], smoothing=False
        )
        self.assertGreater(smoothed, 0.0)
        self.assertEqual(unsmoothed, 0.0)

    def test_brevity_penalty_uses_closest_reference(self) -> None:
        generated = [1, 2, 3, 4, 5]
        references = [[1, 2, 3, 4, 5, 6, 7, 8]]
        self.assertAlmostEqual(
            bleu4(generated, references), exp(1.0 - 8.0 / 5.0), places=6
        )

    def test_empty_generated_is_zero(self) -> None:
        self.assertEqual(bleu4([], [[1, 2, 3, 4]]), 0.0)
        with self.assertRaises(ValueError):
            bleu4([1], [])


class SuiteTests(unittest.TestCase):
    def test_counts_and_types(self) -> None:
        suite = build_eval_suite(
            DEFAULT_EVAL_SEED, 50, VOCAB_SIZE, CAPTION_LEN
        )
        self.assertEqual(len(suite.pairs), 50)
        self.assertEqual(len(suite.vqa), 50)
        self.assertEqual(len(suite.caps), 50)
        self.assertEqual(suite.content_len, CONTENT_LEN)
        self.assertEqual(len(list(suite)), 3)
        for pair in suite.pairs:
            self.assertEqual(pair.image.shape, (1, 8, 8))
            self.assertEqual(pair.caption_ids.shape, (CAPTION_LEN,))
        for sample in suite.vqa:
            self.assertEqual(sample.question_ids[0], BOS_ID)
            slot = int(sample.question_ids[-1]) - suite.question_offset
            self.assertTrue(0 <= slot < CONTENT_LEN)
            self.assertTrue(
                CONTENT_OFFSET
                <= sample.answer_id
                < CONTENT_OFFSET + CONTENT_VOCAB
            )
        for caption_sample in suite.caps:
            self.assertEqual(len(caption_sample.reference_ids), 3)
            for reference in caption_sample.reference_ids:
                self.assertEqual(reference[0], BOS_ID)
                self.assertEqual(reference[1 + CONTENT_LEN], EOS_ID)

    def test_deterministic_and_seed_sensitive(self) -> None:
        first = build_eval_suite(DEFAULT_EVAL_SEED, 8, VOCAB_SIZE, 10)
        second = build_eval_suite(DEFAULT_EVAL_SEED, 8, VOCAB_SIZE, 10)
        other = build_eval_suite(DEFAULT_EVAL_SEED + 1, 8, VOCAB_SIZE, 10)
        np.testing.assert_array_equal(
            first.pairs[0].image, second.pairs[0].image
        )
        np.testing.assert_array_equal(
            first.pairs[0].caption_ids, second.pairs[0].caption_ids
        )
        self.assertFalse(
            np.array_equal(first.pairs[0].image, other.pairs[0].image)
        )

    def test_short_caption_length(self) -> None:
        suite = build_eval_suite(3, 4, VOCAB_SIZE, 6)
        self.assertEqual(suite.content_len, 4)
        for sample in suite.vqa:
            slot = int(sample.question_ids[-1]) - suite.question_offset
            self.assertTrue(0 <= slot < 4)

    def test_validation(self) -> None:
        with self.assertRaises(ValueError):
            build_eval_suite(0, 0, VOCAB_SIZE, CAPTION_LEN)
        with self.assertRaises(ValueError):
            build_eval_suite(0, 4, 10, CAPTION_LEN)
        with self.assertRaises(ValueError):
            build_eval_suite(0, 4, VOCAB_SIZE, 2)
        with self.assertRaises(ValueError):
            build_eval_suite(-1, 4, VOCAB_SIZE, CAPTION_LEN)


class RenderTests(unittest.TestCase):
    def test_content_codes_land_in_expected_patch(self) -> None:
        tokens = [3, 4, 5, 6, 7, 8]
        rng = np.random.default_rng(0)
        image = render_image(tokens, rng)[0]
        patches = patchify(image[None, None, :, :], 2)[0]
        self.assertEqual(content_token_indices(2), (1, 2))
        for position, patch_index in enumerate(
            content_patch_indices(CONTENT_LEN)
        ):
            patch = patches[patch_index]
            self.assertAlmostEqual(
                float(patch[0]),
                float(np.cos(2.0 * np.pi * (tokens[position] - 3) / CONTENT_VOCAB)),
                places=1,
            )


class ModelIntegrationTests(unittest.TestCase):
    def test_forward_shapes_and_loss_breakdown(self) -> None:
        model = _small_model()
        corpus = make_mock_corpus(seed=7, n_pairs=16)
        output = model.forward(
            corpus.images[:4], corpus.captions[:4]
        )
        self.assertEqual(output.image_emb.shape, (4, 16))
        self.assertEqual(output.text_emb.shape, (4, 16))
        self.assertEqual(output.projected.shape, (4, 17, 16))
        self.assertEqual(output.vision_tokens.shape, (4, 17, 16))
        self.assertEqual(output.logits.shape, (4, CAPTION_LEN - 1, 67))
        losses = model.losses(output)
        self.assertGreaterEqual(losses.contrastive, 0.0)
        self.assertGreaterEqual(losses.lm, 0.0)
        self.assertGreaterEqual(losses.caption, 0.0)
        self.assertGreaterEqual(losses.vqa, 0.0)
        self.assertAlmostEqual(
            losses.total,
            losses.contrastive
            + losses.lm
            + losses.caption
            + losses.vqa,
            places=5,
        )

    def test_backward_populates_head_gradients(self) -> None:
        model = _small_model()
        corpus = make_mock_corpus(seed=8, n_pairs=16)
        model.loss_and_backward(
            corpus.images[:8], corpus.captions[:8]
        )
        for parameter in model.parameters():
            self.assertTrue(
                np.all(np.isfinite(parameter.grad)),
                parameter.name,
            )
        self.assertGreater(
            float(np.abs(model.caption_head.fc1.weight.grad).sum()),
            0.0,
        )
        self.assertGreater(
            float(
                np.abs(
                    model.vqa_head.question_embedding.table.grad
                ).sum()
            ),
            0.0,
        )

    def test_head_only_updates_reduce_caption_and_vqa_loss(self) -> None:
        model = _small_model()
        corpus = make_mock_corpus(seed=9, n_pairs=32)
        optimizer = Adam(model.head_parameters(), lr=3e-2)
        first = model.loss_and_backward(
            corpus.images[:16],
            corpus.captions[:16],
            lm_weight=0.0,
            caption_weight=1.0,
            vqa_weight=1.0,
        )
        latest = first
        for _ in range(30):
            latest = model.loss_and_backward(
                corpus.images[:16],
                corpus.captions[:16],
                lm_weight=0.0,
                caption_weight=1.0,
                vqa_weight=1.0,
            )
            optimizer.step()
        self.assertLess(latest.caption, first.caption * 0.5)
        self.assertLess(latest.vqa, first.vqa * 0.5)

    def test_evaluate_returns_bounded_metrics(self) -> None:
        model = build_default_model(seed=62)
        suite = build_eval_suite(
            DEFAULT_EVAL_SEED, 12, VOCAB_SIZE, CAPTION_LEN
        )
        first = evaluate(model, suite)
        second = evaluate(model, suite)
        self.assertEqual(first, second)
        self.assertEqual(first["n_samples"], 12.0)
        expected = {
            "retrieval_r1",
            "retrieval_r5",
            "retrieval_r10",
            "retrieval_r1_i2t",
            "retrieval_r5_i2t",
            "retrieval_r10_i2t",
            "vqa_em",
            "bleu4",
            "n_samples",
        }
        self.assertEqual(set(first), expected)
        for key, value in first.items():
            if key != "n_samples":
                self.assertGreaterEqual(value, 0.0)
                self.assertLessEqual(value, 1.0)

    def test_train_reduces_corpus_and_head_losses(self) -> None:
        model = _small_model()
        corpus = make_mock_corpus(seed=10, n_pairs=32)
        report = train(
            model,
            corpus,
            steps=8,
            batch_size=8,
            lr=DEFAULT_LR,
            head_lr=3e-2,
            log_every=100,
            print_fn=_noop,
        )
        self.assertEqual(len(report.records), 8)
        self.assertLess(report.final.total, report.initial.total)
        self.assertLess(report.final.caption, report.initial.caption)
        self.assertLess(report.final.vqa, report.initial.vqa)


class LatentBugRegressionTests(unittest.TestCase):
    def test_loss_gradients_keep_float_dtypes(self) -> None:
        image_int = np.array([[1, 2], [3, 4]], dtype=np.int64)
        text_int = np.array([[4, 3], [2, 1]], dtype=np.int64)

        _, d_image, d_text, _ = info_nce_loss_and_grad(
            image_int, text_int, 1.0
        )
        self.assertEqual(d_image.dtype, np.dtype(np.float64))
        self.assertEqual(d_text.dtype, np.dtype(np.float64))
        self.assertGreater(float(np.abs(d_image).sum()), 0.0)

        _, d_image, d_text, _ = info_nce_loss_and_grad(
            image_int.astype(np.float32), text_int.astype(np.float64), 1.0
        )
        self.assertEqual(d_image.dtype, np.dtype(np.float32))
        self.assertEqual(d_text.dtype, np.dtype(np.float64))

        logits = np.array([[[1, 2], [2, 1]]], dtype=np.int64)
        targets = np.array([[1, PAD_ID]], dtype=np.int64)
        loss, dlogits = lm_loss_and_grad(logits, targets, PAD_ID)
        self.assertGreater(loss, 0.0)
        self.assertEqual(dlogits.dtype, np.dtype(np.float64))
        self.assertGreater(float(np.abs(dlogits).sum()), 0.0)

        logits_f64 = np.array([[1.0, 2.0]], dtype=np.float64)
        _, cross_grad = _cross_entropy_and_grad(
            logits_f64, np.array([1], dtype=np.int64)
        )
        self.assertEqual(cross_grad.dtype, np.dtype(np.float64))
        with self.assertRaises(ValueError):
            _cross_entropy(
                np.array([[0.0, -np.inf]]), np.array([1], dtype=np.int64)
            )

    def test_temperature_is_pure_and_clamped_derivative_is_zero(self) -> None:
        model = _small_model()
        model.log_temperature.data[...] = np.float32(log(10.0))
        before = model.log_temperature.data.copy()

        tau, dtau = model.temperature()

        self.assertAlmostEqual(tau, 1.0)
        self.assertEqual(dtau, 0.0)
        np.testing.assert_array_equal(model.log_temperature.data, before)
        model._project_temperature()
        self.assertAlmostEqual(
            float(model.log_temperature.data.item()), 0.0, places=6
        )

        model.log_temperature.data[...] = np.float32(-10.0)
        before = model.log_temperature.data.copy()
        tau, dtau = model.temperature()
        self.assertAlmostEqual(tau, 0.01)
        self.assertEqual(dtau, 0.0)
        np.testing.assert_array_equal(model.log_temperature.data, before)
        model._project_temperature()
        self.assertAlmostEqual(
            float(model.log_temperature.data.item()), log(0.01), places=6
        )

    def test_non_finite_weights_optimizer_and_clipping_are_rejected(self) -> None:
        model = _small_model()
        corpus = make_mock_corpus(0, 8)
        output = model.forward(corpus.images[:2], corpus.captions[:2])
        for weight in (float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                model.losses(output, lm_weight=weight)

        parameter = Parameter("p", np.ones(2, dtype=np.float32))
        with self.assertRaises(ValueError):
            Adam([parameter], lr=float("nan"))
        optimizer = Adam([parameter], lr=1e-3)
        parameter.grad.fill(np.nan)
        data_before = parameter.data.copy()
        first_before = optimizer.first_moment[0].copy()

        with self.assertRaises(ValueError):
            optimizer.step()
        with self.assertRaises(ValueError):
            clip_grad_norm([parameter], 1.0)

        self.assertEqual(optimizer.step_count, 0)
        np.testing.assert_array_equal(parameter.data, data_before)
        np.testing.assert_array_equal(
            optimizer.first_moment[0], first_before
        )

    def test_constructor_corpus_and_scalar_input_contracts(self) -> None:
        with self.assertRaises(ValueError):
            MockCorpus(
                images=np.zeros((0, 1, 8, 8), dtype=np.float32),
                captions=np.zeros((0, CAPTION_LEN), dtype=np.int64),
                seed=0,
            )
        with self.assertRaises(ValueError):
            MultimodalModel(
                vision_encoder=SmallViT(
                    hidden=16, heads=2, layers=1, ff_hidden=32, seed=0
                ),
                image_projector=ImageProjector(16, 32, 16, seed=1),
                text_encoder=TextEncoder(10, 16, 16, seed=2),
                decoder=CrossAttentionDecoder(
                    vocab_size=32,
                    hidden=32,
                    heads=4,
                    layers=1,
                    ff_hidden=64,
                    max_seq_len=CAPTION_LEN,
                    memory_dim=16,
                    seed=3,
                ),
                caption_head=CaptionHead(
                    input_dim=16,
                    vocab_size=CONTENT_VOCAB,
                    hidden=32,
                    seed=4,
                ),
                vqa_head=VQAHead(
                    joint_dim=16,
                    hidden=VQA_HIDDEN,
                    answer_vocab=CONTENT_VOCAB,
                    question_vocab=CONTENT_LEN,
                    seed=5,
                ),
            )
        with self.assertRaises(ValueError):
            MultimodalModel(
                vision_encoder=SmallViT(
                    image_size=4,
                    patch_size=4,
                    hidden=16,
                    heads=2,
                    layers=1,
                    ff_hidden=32,
                    seed=0,
                ),
                image_projector=ImageProjector(16, 32, 16, seed=1),
                text_encoder=TextEncoder(67, 16, 16, seed=2),
                decoder=CrossAttentionDecoder(
                    vocab_size=67,
                    hidden=32,
                    heads=4,
                    layers=1,
                    ff_hidden=64,
                    max_seq_len=CAPTION_LEN,
                    memory_dim=16,
                    seed=3,
                ),
                caption_head=CaptionHead(
                    input_dim=16,
                    vocab_size=CONTENT_VOCAB,
                    hidden=32,
                    seed=4,
                ),
                vqa_head=VQAHead(
                    joint_dim=16,
                    hidden=VQA_HIDDEN,
                    answer_vocab=CONTENT_VOCAB,
                    question_vocab=CONTENT_LEN,
                    seed=5,
                ),
            )
        with self.assertRaises(ValueError):
            _small_model().vision_encoder.forward(
                np.array(1.0, dtype=np.float32)
            )

    def test_backward_accumulates_and_loss_and_backward_replaces(self) -> None:
        model = build_default_model(seed=62)
        corpus = make_mock_corpus(seed=62, n_pairs=4)
        images = corpus.images[:2]
        captions = corpus.captions[:2]
        output = model.forward(images, captions)

        model.zero_grad()
        model.backward(output)
        first = model.caption_head.fc2.bias.grad.copy()
        model.backward(output)
        second = model.caption_head.fc2.bias.grad.copy()

        np.testing.assert_allclose(second, 2.0 * first, rtol=1e-6, atol=1e-8)

        model.caption_head.fc2.bias.grad.fill(5.0)
        model.loss_and_backward(images, captions)
        np.testing.assert_allclose(
            model.caption_head.fc2.bias.grad, first, rtol=1e-6, atol=1e-8
        )
        self.assertFalse(
            np.allclose(model.caption_head.fc2.bias.grad, first + 5.0)
        )

    def test_builders_and_metrics_reject_invalid_inputs(self) -> None:
        with self.assertRaises(ValueError):
            make_caption(cast(list[int], [3.9]), 5)
        with self.assertRaises(ValueError):
            render_image(
                cast(list[int], [3.9]), np.random.default_rng(0)
            )
        with self.assertRaises(ValueError):
            bleu4(
                cast(list[int], [1.9, 2.0, 3.0, 4.0]),
                [[1, 2, 3, 4]],
            )

        scores = cosine_similarity_matrix(
            np.ones((2, 3)), np.ones((4, 3))
        )
        self.assertEqual(scores.shape, (2, 4))
        np.testing.assert_allclose(scores, np.ones((2, 4)))

    def test_train_rejects_non_finite_learning_rates(self) -> None:
        model = _small_model()
        corpus = make_mock_corpus(0, 8)
        calls = (
            lambda: train(
                model,
                corpus,
                steps=1,
                batch_size=4,
                lr=float("nan"),
                print_fn=lambda _: None,
            ),
            lambda: train(
                model,
                corpus,
                steps=1,
                batch_size=4,
                head_lr=float("nan"),
                print_fn=lambda _: None,
            ),
        )
        for call in calls:
            before = [
                parameter.data.copy() for parameter in model.parameters()
            ]
            with self.assertRaises(ValueError):
                call()
            for original, parameter in zip(
                before, model.parameters(), strict=True
            ):
                np.testing.assert_array_equal(parameter.data, original)


class CorpusTests(unittest.TestCase):
    def test_mock_corpus_is_deterministic_and_well_formed(self) -> None:
        first = make_mock_corpus(seed=11, n_pairs=12)
        second = make_mock_corpus(seed=11, n_pairs=12)
        np.testing.assert_array_equal(first.images, second.images)
        np.testing.assert_array_equal(first.captions, second.captions)
        self.assertEqual(first.images.shape, (12, 1, 8, 8))
        self.assertEqual(first.captions.shape, (12, CAPTION_LEN))
        self.assertTrue(np.all(first.captions[:, 0] == BOS_ID))
        self.assertTrue(
            np.all(first.captions[:, 1 + CONTENT_LEN] == EOS_ID)
        )
        self.assertTrue(
            np.all(first.captions[:, 2 + CONTENT_LEN :] == PAD_ID)
        )
        content = first.captions[:, 1 : 1 + CONTENT_LEN]
        self.assertTrue(np.all(content >= CONTENT_OFFSET))
        self.assertTrue(
            np.all(content < CONTENT_OFFSET + CONTENT_VOCAB)
        )


if __name__ == "__main__":
    unittest.main()
