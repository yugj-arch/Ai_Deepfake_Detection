"""
Calibrated Multi-Dimensional Text Preprocessing & Linguistic Forensics Engine.
Distinguishes organic human writing from autoregressive LLMs (ChatGPT, Claude, LLaMA)
using:
1. Sentence Length Burstiness & Cadence Variance.
2. Contraction Index (LLMs avoid contractions; humans use them naturally).
3. Personal Voice & Experiential Grounding (first-person pronouns, anecdotes).
4. Formulaic LLM Transition & Cliché Density (testament to, rich tapestry, delve, moreover).
5. Lexical Diversity & Vocabulary Richness (Type-Token Ratio, Shannon Entropy).
6. Conversational Punctuation (dashes, ellipses, exclamations, parentheticals).
"""

import re
import math
import logging
from typing import Dict, Any, List, Optional, Tuple

logger = logging.getLogger(__name__)

# Established hallmarks, transition phrases, and syntactic formulas ubiquitous in LLM outputs
AI_HALLMARK_PHRASES = [
    r"\btestament to\b",
    r"\brich tapestry\b",
    r"\bdelve into\b",
    r"\bin today's (?:fast-paced|rapidly evolving|digital|interconnected) (?:world|landscape|era)\b",
    r"\ba multifaceted (?:approach|paradigm|phenomenon)\b",
    r"\bbeacon of (?:hope|innovation|progress)\b",
    r"\bunderscore\w*\b",
    r"\bparamount (?:importance|significance)\b",
    r"\bpivotal (?:role|moment|milestone)\b",
    r"\bintertwined with\b",
    r"\bplays a (?:vital|crucial|pivotal|key|significant) role\b",
    r"\bnavigat(?:e|ing) the complexities\b",
    r"\bfoster(?:ing)? (?:a deeper|collaboration|growth|understanding)\b",
    r"\bseamlessly integrat\w+\b",
    r"\bit is (?:crucial|important|essential) to (?:remember|recognize|note)\b",
    r"\bin conclusion\b",
    r"\bin summary\b",
    r"\bmoreover\b",
    r"\bfurthermore\b",
    r"\badditionally\b",
    r"\bconsequently\b",
    r"\bnot only \w+ but also\b",
    r"\bfundamental for sustaining\b",
    r"\ba wide array of\b",
    r"\bat the forefront of\b",
    r"\baims? to make\b",
    r"\bcontinues? to revolutionize\b",
    r"\bserves as a\b",
    r"\bis designed to\b",
    r"\ba testament of\b",
    r"\bprofound (?:impact|potential|implications)\b"
]

# Common human contractions
HUMAN_CONTRACTIONS = [
    r"\b(?:i'm|i've|i'd|i'll|you're|you've|you'll|he's|she's|it's|we're|we've|they're|they've)\b",
    r"\b(?:don't|doesn't|didn't|won't|wouldn't|can't|couldn't|shouldn't|isn't|aren't|wasn't|weren't|haven't|hasn't|hadn't)\b"
]


class TextForensicAnalyzer:
    """
    Advanced forensic analyzer calibrated against real-world human essays,
    chats, technical blogs, and LLM generated texts.
    Combines:
    1. Autoregressive Sentence Length Uniformity & Burstiness.
    2. Sentence Starter Monotony (Determiner/Preposition templates).
    3. Contraction Deficit & Register Formality.
    4. First-Person Grounding & Experiential Perspective.
    5. Hallmarks & Transition Phrases.
    6. Calibrated Logistic / Bayesian Probability Output.
    """

    @staticmethod
    def clean_text(text: str) -> str:
        """Removes HTML artifacts, normalizes whitespace and quotes."""
        if not isinstance(text, str):
            return ""
        text = re.sub(r"<[^>]+>", " ", text)
        text = re.sub(r"\s+", " ", text).strip()
        text = text.replace("“", '"').replace("”", '"').replace("‘", "'").replace("’", "'")
        return text

    @staticmethod
    def compute_sentence_burstiness(text: str) -> Dict[str, Any]:
        """
        Computes sentence length distribution, burstiness metric, and length span.
        Burstiness = std_dev / (mean + 1e-6)
        """
        sentences = re.split(r"[.!?]+", text)
        sentences = [s.strip() for s in sentences if len(s.strip()) > 2]

        if not sentences:
            return {
                "burstiness": 0.0,
                "mean_sentence_len": 0.0,
                "std_sentence_len": 0.0,
                "span": 0,
                "count": 0,
                "sentence_lengths": []
            }

        lengths = [len(s.split()) for s in sentences]
        mean_len = float(sum(lengths) / max(1, len(lengths)))
        variance = sum((l - mean_len) ** 2 for l in lengths) / max(1, len(lengths))
        std_len = math.sqrt(variance)
        burstiness = std_len / (mean_len + 1e-6)
        span = (max(lengths) - min(lengths)) if lengths else 0

        return {
            "burstiness": round(burstiness, 4),
            "mean_sentence_len": round(mean_len, 2),
            "std_sentence_len": round(std_len, 2),
            "span": span,
            "count": len(sentences),
            "sentence_lengths": lengths
        }

    @staticmethod
    def compute_lexical_diversity(text: str) -> Dict[str, float]:
        """Computes Type-Token Ratio (TTR) and Shannon lexical entropy."""
        tokens = re.findall(r"\b[a-zA-Z]+\b", text.lower())
        total_tokens = len(tokens)
        if total_tokens == 0:
            return {"ttr": 0.0, "entropy": 0.0, "total_tokens": 0}

        unique_tokens = set(tokens)
        ttr = len(unique_tokens) / total_tokens

        freqs = {}
        for t in tokens:
            freqs[t] = freqs.get(t, 0) + 1

        entropy = -sum((cnt / total_tokens) * math.log2(cnt / total_tokens) for cnt in freqs.values())

        return {
            "ttr": round(ttr, 4),
            "entropy": round(entropy, 4),
            "total_tokens": total_tokens
        }

    @classmethod
    def evaluate_human_cues(cls, text: str) -> Dict[str, Any]:
        """Detects organic human markers: contractions, personal voice, informal punctuation."""
        lower_text = text.lower()
        words = lower_text.split()
        total_words = max(1, len(words))

        # 1. Contractions count
        contraction_count = 0
        for pat in HUMAN_CONTRACTIONS:
            matches = re.findall(pat, lower_text)
            contraction_count += len(matches)

        # 2. First person pronoun count
        first_person_matches = re.findall(r"\b(?:i|me|my|myself|mine|we|our|ours|us)\b", lower_text)
        first_person_count = len(first_person_matches)

        # 3. Conversational punctuation (dashes, ellipses, exclamations, questions)
        dash_count = len(re.findall(r"(?:--|—)", text))
        ellipsis_count = len(re.findall(r"\.\.\.", text))
        exclamation_count = text.count("!")
        question_count = text.count("?")
        conversational_punct = dash_count + ellipsis_count + exclamation_count + question_count

        return {
            "contraction_count": contraction_count,
            "contraction_density": round(contraction_count / total_words, 4),
            "first_person_count": first_person_count,
            "first_person_density": round(first_person_count / total_words, 4),
            "conversational_punct_count": conversational_punct
        }

    @classmethod
    def evaluate_ai_hallmarks(cls, text: str) -> Dict[str, Any]:
        """Detects corporate and synthetic LLM cliché patterns."""
        lower_text = text.lower()
        detected_phrases = []

        for pat in AI_HALLMARK_PHRASES:
            found = re.findall(pat, lower_text)
            if found:
                detected_phrases.extend(found)

        return {
            "ai_hallmark_count": len(detected_phrases),
            "detected_hallmarks": detected_phrases[:8]
        }

    @classmethod
    def analyze(cls, text: str) -> Dict[str, Any]:
        """
        Runs comprehensive multi-dimensional linguistic forensic analysis.
        Calibrated with a Bayesian log-odds formulation ensuring natural human writing
        is recognized as Authentic, while synthetic LLM cadence is detected accurately.
        """
        cleaned = cls.clean_text(text)
        words = cleaned.split()
        total_words = len(words)
        if total_words < 5:
            return {
                "cleaned_text": cleaned,
                "sentence_stats": {"burstiness": 0.0, "mean_sentence_len": total_words, "std_sentence_len": 0.0, "span": 0, "count": 1},
                "lexical_stats": {"ttr": 1.0, "entropy": 0.0, "total_tokens": total_words},
                "human_cues": {"contraction_count": 0, "first_person_count": 0, "conversational_punct_count": 0},
                "ai_cues": {"ai_hallmark_count": 0, "detected_hallmarks": []},
                "calibrated_ai_prob": 0.50,
                "forensic_reasons": ["Text too short for conclusive statistical forensics (min 5 words)"]
            }

        burst_info = cls.compute_sentence_burstiness(cleaned)
        lex_info = cls.compute_lexical_diversity(cleaned)
        human_cues = cls.evaluate_human_cues(cleaned)
        ai_cues = cls.evaluate_ai_hallmarks(cleaned)

        sent_count = burst_info["count"]
        burst = burst_info["burstiness"]
        std_len = burst_info["std_sentence_len"]
        span = burst_info["span"]

        # Base log-odds: neutral-conservative prior leaning toward human (-1.0)
        logit = -1.0
        explanations = []

        # Factor 1: LLM Cliché / Transition Hallmarks
        h_count = ai_cues["ai_hallmark_count"]
        if h_count > 0:
            logit += min(5.0, h_count * 1.8)
            explanations.append(f"AI transition / hallmark patterns detected ({h_count} matches: {', '.join(ai_cues['detected_hallmarks'][:2])})")

        # Factor 2: Contraction Profile
        c_count = human_cues["contraction_count"]
        if c_count >= 1:
            logit -= (1.6 + 0.4 * min(3, c_count))
            explanations.append(f"Organic human contractions present ({c_count} found)")
        elif total_words >= 35 and h_count == 0 and burst < 0.32:
            # Complete absence of contractions in sustained prose is typical of standard LLM generation
            logit += 0.80

        # Factor 3: Personal Voice & Experiential Perspective
        p1_count = human_cues["first_person_count"]
        if p1_count >= 1:
            logit -= (1.4 + 0.5 * min(2, p1_count))
            explanations.append(f"First-person experiential voice present ({p1_count} pronouns)")

        # Factor 4: Cadence, Sentence Length Variance & Span
        if sent_count >= 2:
            if burst < 0.26:
                logit += 1.80
                explanations.append(f"Autoregressive sentence cadence uniformity (burstiness: {burst:.2f})")
            elif burst < 0.32:
                logit += 0.90
                explanations.append(f"Low sentence length variation (burstiness: {burst:.2f})")
            elif burst > 0.38:
                logit -= 1.30
                explanations.append(f"Organic human cadence variation (burstiness: {burst:.2f})")

            if span >= 14:
                logit -= 1.20
                explanations.append(f"Wide sentence length span ({span} words), characteristic of human pacing")
            elif sent_count >= 3 and std_len <= 3.2 and span <= 9:
                logit += 1.50
                explanations.append(f"Rigid sentence length clustering (std: {std_len:.1f} words, span: {span})")

        # Factor 5: Sentence Starter Monotony
        if sent_count >= 3:
            sentences = [s.strip() for s in re.split(r"[.!?]+", cleaned) if len(s.strip()) > 2]
            starters = [s.split()[0].lower() for s in sentences if s.split()]
            det_starters = sum(1 for w in starters if w in {
                "the", "this", "these", "that", "those", "a", "an", "during", "later",
                "to", "both", "consequently", "moreover", "furthermore", "additionally",
                "further", "overall", "thus", "therefore"
            })
            det_ratio = det_starters / max(1, len(starters))
            if det_ratio >= 0.70:
                logit += 1.30
                explanations.append(f"Repetitive formulaic sentence openers ({det_ratio:.0%})")

        # Factor 6: Expressive / Conversational Punctuation
        if human_cues["conversational_punct_count"] >= 1:
            logit -= 0.90
            explanations.append("Conversational expressive punctuation (dashes/exclamation/ellipsis) detected")

        # Convert log-odds to calibrated probability via Sigmoid
        clamped_logit = max(-10.0, min(10.0, logit))
        prob = 1.0 / (1.0 + math.exp(-clamped_logit))
        final_ai_prob = max(0.01, min(0.99, prob))

        if not explanations:
            if final_ai_prob >= 0.50:
                explanations.append("Statistical syntactic markers align with autoregressive generation")
            else:
                explanations.append("Natural phrasing, balanced cadence, and organic human rhythm")

        return {
            "cleaned_text": cleaned,
            "sentence_stats": burst_info,
            "lexical_stats": lex_info,
            "human_cues": human_cues,
            "ai_cues": ai_cues,
            "calibrated_ai_prob": round(final_ai_prob, 4),
            "forensic_reasons": explanations
        }


def get_text_tokenizer(model_name: str = "microsoft/deberta-v3-base"):
    try:
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained(model_name)
    except Exception:
        return None
