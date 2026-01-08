"""
Embedding-based Classifier - Uses sentence embeddings + clustering + LLM naming.

This is the most reliable approach:
1. Embed tickets using sentence-transformers (fast, local)
2. Cluster similar tickets together (deterministic)
3. Ask LLM to name each cluster (one call per cluster, not per ticket)
"""

import numpy as np
from collections import defaultdict
from dataclasses import dataclass
from typing import List, Dict, Optional, Tuple
from loguru import logger

from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score

from src.llm_providers.base import LLMProvider
from src.agent.classifier import Theme, ClassificationResult
from src.utils.data_loader import Ticket
from src.metrics.quality_metrics import QualityMetrics


# Prompt for naming a cluster
CLUSTER_NAMING_PROMPT = """Here are {count} related support tickets grouped together:

{tickets}

These tickets share a common theme. What is it?

Respond with ONLY a short category name (2-5 words) that describes what these tickets are about.
Be specific - focus on the actual problem or request, not generic terms.

Category name:"""


class EmbeddingClassifier:
    """
    Hybrid classifier using embeddings for clustering and LLM for naming.
    
    Much faster and more reliable than pure LLM classification.
    """
    
    def __init__(
        self,
        provider: LLMProvider,
        embedding_model: str = "all-MiniLM-L6-v2",
        n_clusters: Optional[int] = None,
        min_clusters: int = 12,
        max_clusters: int = 20,
        use_tfidf: bool = False,
        domain_stop_words: Optional[List[str]] = None,
    ):
        """
        Initialize the embedding classifier.
        
        Args:
            provider: LLM provider for cluster naming
            embedding_model: Sentence transformer model name
            n_clusters: Fixed number of clusters (auto if None)
            min_clusters: Minimum clusters for auto mode
            max_clusters: Maximum clusters for auto mode
            use_tfidf: Use TF-IDF instead of neural embeddings
            domain_stop_words: Domain-specific words to exclude from TF-IDF
        """
        self.provider = provider
        self.embedding_model_name = embedding_model
        self.n_clusters = n_clusters
        self.min_clusters = min_clusters
        self.max_clusters = max_clusters
        self.use_tfidf = use_tfidf
        
        if use_tfidf:
            logger.info("Using TF-IDF vectorization")
            from sklearn.feature_extraction.text import TfidfVectorizer
            
            # Generic stop words (common in any ticket system)
            generic_stop_words = [
                'customer', 'ticket', 'request', 'would', 'like', 'want', 'wants',
                'need', 'needs', 'please', 'thanks', 'team', 'support', 'https',
                'com', 'atlassian', 'zendesk', 'slack', 'jira', 'net', 'org',
            ]
            
            # Add domain-specific stop words from config
            if domain_stop_words:
                generic_stop_words.extend(domain_stop_words)
            
            # Combine with English stop words
            from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
            all_stop_words = list(ENGLISH_STOP_WORDS) + generic_stop_words
            
            self.vectorizer = TfidfVectorizer(
                max_features=300,
                stop_words=all_stop_words,
                ngram_range=(1, 2),  # Include bigrams
                sublinear_tf=True,   # Normalize term frequency
                min_df=2,            # Must appear in at least 2 docs
                max_df=0.5,          # Must appear in < 50% of docs
            )
            self.embedder = None
        else:
            # Load embedding model
            logger.info(f"Loading embedding model: {embedding_model}")
            from sentence_transformers import SentenceTransformer
            self.embedder = SentenceTransformer(embedding_model)
            self.vectorizer = None
            logger.info("Embedding model loaded")
    
    def classify(
        self,
        tickets: List[Ticket],
        show_progress: bool = True,
    ) -> ClassificationResult:
        """
        Classify tickets using embedding + clustering + LLM naming.
        
        Args:
            tickets: List of tickets to classify
            show_progress: Show progress messages
            
        Returns:
            ClassificationResult with themes
        """
        logger.info(f"Classifying {len(tickets)} tickets using embeddings")
        
        # Step 1: Create embeddings/vectors
        if show_progress:
            method = "TF-IDF vectors" if self.use_tfidf else "embeddings"
            print(f"  Step 1: Creating {method}...")
        
        texts = [self._ticket_to_text(t) for t in tickets]
        
        if self.use_tfidf:
            embeddings = self.vectorizer.fit_transform(texts).toarray()
        else:
            embeddings = self.embedder.encode(texts, show_progress_bar=show_progress)
        
        logger.info(f"Created {len(embeddings)} vectors")
        
        # Step 2: Cluster
        if show_progress:
            print("  Step 2: Clustering similar tickets...")
        
        n_clusters = self.n_clusters or self._find_optimal_clusters(embeddings)
        
        # Use Agglomerative for better cluster quality
        clustering = AgglomerativeClustering(n_clusters=n_clusters)
        cluster_labels = clustering.fit_predict(embeddings)
        
        # Group tickets by cluster
        clusters = defaultdict(list)
        for i, label in enumerate(cluster_labels):
            clusters[label].append(tickets[i])
        
        logger.info(f"Created {len(clusters)} clusters")
        
        # Step 3: Name clusters using LLM
        if show_progress:
            print(f"  Step 3: Naming {len(clusters)} clusters...")
        
        themes = []
        for cluster_id, cluster_tickets in clusters.items():
            if show_progress:
                print(f"    Naming cluster {cluster_id + 1}/{len(clusters)} ({len(cluster_tickets)} tickets)...")
            
            name = self._name_cluster(cluster_tickets)
            
            theme = Theme(
                name=name,
                description=f"Cluster of {len(cluster_tickets)} related tickets",
                ticket_ids=[t.ticket_id for t in cluster_tickets],
                ticket_count=len(cluster_tickets),
            )
            themes.append(theme)
        
        # Sort by ticket count
        themes.sort(key=lambda t: t.ticket_count, reverse=True)
        
        # Build result
        input_ids = [t.ticket_id for t in tickets]
        result = ClassificationResult(
            themes=themes,
            total_tickets=len(tickets),
            analysis_notes=f"Embedding-based classification: {len(themes)} clusters using {self.embedding_model_name}",
            provider=self.provider.provider_name,
            model=self.provider.config.model,
            input_ticket_ids=input_ids,
        )
        
        # Calculate quality
        metrics = QualityMetrics(input_ticket_ids=input_ids)
        result.quality_report = metrics.calculate(
            [t.to_dict() for t in themes],
            len(tickets),
        )
        
        if show_progress:
            print(f"  Done! Quality score: {result.quality_report.overall_score:.0%}")
        
        return result
    
    def _ticket_to_text(self, ticket: Ticket, max_words: int = 50) -> str:
        """
        Convert ticket to normalized text for embedding.
        
        Normalizes word count so long tickets don't dominate clustering.
        Focuses on summary + key description words.
        """
        import re
        
        # Start with summary (most important)
        text = ticket.summary
        
        if ticket.description:
            # Clean description
            desc = ticket.description
            
            # Remove URLs
            desc = re.sub(r'http[s]?://\S+', '', desc)
            # Remove email addresses
            desc = re.sub(r'\S+@\S+', '', desc)
            # Remove special characters but keep spaces
            desc = re.sub(r'[^\w\s]', ' ', desc)
            # Normalize whitespace
            desc = ' '.join(desc.split())
            
            # Take first N words from description
            words = desc.split()[:max_words]
            if words:
                text += " " + " ".join(words)
        
        return text
    
    def _find_optimal_clusters(self, embeddings: np.ndarray) -> int:
        """Find optimal number of clusters using silhouette score."""
        best_score = -1
        best_n = self.min_clusters
        
        for n in range(self.min_clusters, self.max_clusters + 1):
            kmeans = KMeans(n_clusters=n, random_state=42, n_init=10)
            labels = kmeans.fit_predict(embeddings)
            
            score = silhouette_score(embeddings, labels)
            
            if score > best_score:
                best_score = score
                best_n = n
        
        logger.info(f"Optimal clusters: {best_n} (silhouette: {best_score:.3f})")
        return best_n
    
    def _name_cluster(self, tickets: List[Ticket]) -> str:
        """Ask LLM to name a cluster of tickets."""
        # Format tickets for prompt (max 5 for brevity)
        sample = tickets[:5]
        tickets_text = "\n".join(
            f"- [{t.ticket_id}] {t.summary}"
            for t in sample
        )
        
        if len(tickets) > 5:
            tickets_text += f"\n... and {len(tickets) - 5} more similar tickets"
        
        prompt = CLUSTER_NAMING_PROMPT.format(
            count=len(tickets),
            tickets=tickets_text,
        )
        
        try:
            response = self.provider.generate_sync(prompt)
            # Clean up response
            name = response.strip().strip('"\'').strip()
            # Take first line only
            name = name.split('\n')[0].strip()
            # Limit length
            if len(name) > 50:
                name = name[:50]
            return name or "Miscellaneous"
        except Exception as e:
            logger.warning(f"Failed to name cluster: {e}")
            return "Miscellaneous"

