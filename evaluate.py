#!/usr/bin/env python3
"""
SUPER DETAILED URL-Based SHL Evaluator
Shows EXACTLY which assessment URLs you're returning vs what you should return
"""

import pandas as pd
import numpy as np
import json
import re
from pathlib import Path
from typing import Dict, List
import logging
from collections import defaultdict
from src.models.recommender import SHLRecommender

logging.basicConfig(level=logging.INFO, format='%(message)s')
logger = logging.getLogger(__name__)


class DetailedURLEvaluator:
    """Detailed URL-based evaluator with full visibility"""

    def __init__(self, recommender: SHLRecommender, labeled_data_path: str):
        self.recommender = recommender
        self.labeled_data_path = labeled_data_path
        self.labeled_data = None
        self.ground_truth_urls = {}  # query -> list of correct URLs
        self.url_to_name = {}  # URL -> assessment name mapping
        self.detailed_results = []

    def load_labeled_data(self):
        """Load labeled dataset and build URL mappings"""
        logger.info(f"\n{'='*80}")
        logger.info(f"📊 Loading labeled data from {self.labeled_data_path}")
        logger.info(f"{'='*80}\n")

        self.labeled_data = pd.read_csv(self.labeled_data_path)
        logger.info(f"✅ Loaded {len(self.labeled_data)} labeled rows\n")

        # Group by query
        for query, group in self.labeled_data.groupby("Query"):
            urls = group["Assessment_url"].tolist()
            self.ground_truth_urls[query] = [self.normalize_url(u) for u in urls]

        logger.info(f"✅ Prepared ground truth for {len(self.ground_truth_urls)} unique queries\n")

        # Build URL to name mapping from catalog
        for assessment in self.recommender.assessments:
            url = assessment.get('url', '')
            name = assessment.get('name', '')
            if url and name:
                self.url_to_name[self.normalize_url(url)] = name

        logger.info(f"✅ Built URL→Name mapping for {len(self.url_to_name)} assessments\n")

    def normalize_url(self, url: str) -> str:
        """Normalize URL for exact matching"""
        return url.rstrip('/').lower()

    def extract_slug_from_url(self, url: str) -> str:
        """Extract readable slug from URL"""
        match = re.search(r'/view/([^/]+)/?$', url)
        if match:
            return match.group(1)
        return url.split('/')[-1] or url.split('/')[-2]

    def calculate_url_recall(self, predicted_urls: List[str],
                            ground_truth_urls: List[str],
                            k: int = 10) -> Dict:
        """Calculate URL-based recall with detailed breakdown"""
        
        # Normalize URLs
        pred_normalized = [self.normalize_url(u) for u in predicted_urls[:k]]
        gt_normalized = [self.normalize_url(u) for u in ground_truth_urls]
        
        # Find matches
        matched_urls = []
        missed_urls = []
        
        for gt_url in gt_normalized:
            if gt_url in pred_normalized:
                rank = pred_normalized.index(gt_url) + 1
                matched_urls.append({
                    'url': gt_url,
                    'name': self.url_to_name.get(gt_url, self.extract_slug_from_url(gt_url)),
                    'rank': rank
                })
            else:
                missed_urls.append({
                    'url': gt_url,
                    'name': self.url_to_name.get(gt_url, self.extract_slug_from_url(gt_url))
                })
        
        # Find what we returned that wasn't in ground truth
        wrong_predictions = []
        for i, pred_url in enumerate(pred_normalized, 1):
            if pred_url not in gt_normalized:
                wrong_predictions.append({
                    'url': pred_url,
                    'name': self.url_to_name.get(pred_url, self.extract_slug_from_url(pred_url)),
                    'rank': i
                })
        
        recall = len(matched_urls) / len(gt_normalized) if gt_normalized else 0.0
        
        return {
            'recall': recall,
            'matched_count': len(matched_urls),
            'total_ground_truth': len(gt_normalized),
            'matched_urls': matched_urls,
            'missed_urls': missed_urls,
            'wrong_predictions': wrong_predictions
        }

    def analyze_balance(self, recommendations: List[Dict]) -> Dict:
        """Analyze test type balance"""
        technical, behavioral, other = 0, 0, 0
        
        for rec in recommendations:
            tt = " ".join(rec.get("test_type", [])).lower()
            if any(w in tt for w in ["knowledge", "skills", "ability", "aptitude"]):
                technical += 1
            elif any(w in tt for w in ["personality", "behavior", "behaviour", "competencies"]):
                behavioral += 1
            else:
                other += 1
        
        return {
            "technical": technical,
            "behavioral": behavioral,
            "other": other,
            "is_balanced": abs(technical - behavioral) <= 3
        }

    def print_detailed_comparison(self, query: str, result: Dict):
        """Print detailed side-by-side comparison"""
        
        print(f"\n{'='*100}")
        print(f"QUERY: {query[:90]}...")
        print(f"{'='*100}\n")
        
        print(f"📊 RECALL: {result['recall']:.1%} ({result['matched_count']}/{result['total_ground_truth']})")
        print(f"⚖️  BALANCE: {result['balance']['technical']} technical, {result['balance']['behavioral']} behavioral, {result['balance']['other']} other")
        
        # Show matched assessments
        if result['matched_urls']:
            print(f"\n✅ CORRECTLY RETURNED ({len(result['matched_urls'])}):")
            for item in sorted(result['matched_urls'], key=lambda x: x['rank']):
                print(f"   Rank #{item['rank']:2d}: {item['name']}")
        
        # Show missed assessments (should have returned but didn't)
        if result['missed_urls']:
            print(f"\n❌ MISSED - Should have returned but didn't ({len(result['missed_urls'])}):")
            for item in result['missed_urls']:
                print(f"   ⚠️  {item['name']}")
                print(f"       URL: {item['url']}")
        
        # Show wrong predictions (returned but shouldn't have)
        if result['wrong_predictions']:
            print(f"\n⚠️  INCORRECTLY RETURNED - Not in ground truth ({len(result['wrong_predictions'])}):")
            for item in result['wrong_predictions'][:5]:  # Show top 5
                print(f"   Rank #{item['rank']:2d}: {item['name']}")
            if len(result['wrong_predictions']) > 5:
                print(f"   ... and {len(result['wrong_predictions']) - 5} more")
        
        print()

    def evaluate_query(self, query: str, ground_truth_urls: List[str], k: int = 10) -> Dict:
        """Evaluate single query with detailed output"""
        
        # Get recommendations
        result = self.recommender.recommend(query, top_k=k)
        recommendations = result.get("recommended_assessments", [])
        
        # Extract URLs
        predicted_urls = [rec.get('url', '') for rec in recommendations]
        
        # Calculate recall
        recall_result = self.calculate_url_recall(predicted_urls, ground_truth_urls, k)
        
        # Analyze balance
        balance = self.analyze_balance(recommendations)
        
        # Combine results
        eval_result = {
            'query': query,
            'recall': recall_result['recall'],
            'matched_count': recall_result['matched_count'],
            'total_ground_truth': recall_result['total_ground_truth'],
            'matched_urls': recall_result['matched_urls'],
            'missed_urls': recall_result['missed_urls'],
            'wrong_predictions': recall_result['wrong_predictions'],
            'balance': balance,
            'all_predictions': [
                {
                    'rank': i+1,
                    'name': rec.get('name', ''),
                    'url': rec.get('url', ''),
                    'test_type': rec.get('test_type', []),
                    'duration': rec.get('duration', 0)
                }
                for i, rec in enumerate(recommendations)
            ]
        }
        
        # Print detailed comparison
        self.print_detailed_comparison(query, eval_result)
        
        return eval_result

    def evaluate_all(self, k: int = 10) -> Dict:
        """Evaluate all queries"""
        
        print(f"\n{'='*100}")
        print(f"STARTING DETAILED EVALUATION ON {len(self.ground_truth_urls)} QUERIES")
        print(f"{'='*100}\n")
        
        results = []
        
        for i, (query, gt_urls) in enumerate(self.ground_truth_urls.items(), 1):
            print(f"\n[QUERY {i}/{len(self.ground_truth_urls)}]")
            
            result = self.evaluate_query(query, gt_urls, k)
            results.append(result)
        
        # Calculate summary statistics
        mean_recall = np.mean([r['recall'] for r in results])
        balanced_count = sum(1 for r in results if r['balance']['is_balanced'])
        balance_rate = balanced_count / len(results) * 100
        
        # Recall distribution
        perfect = sum(1 for r in results if r['recall'] == 1.0)
        high = sum(1 for r in results if 0.7 <= r['recall'] < 1.0)
        medium = sum(1 for r in results if 0.4 <= r['recall'] < 0.7)
        low = sum(1 for r in results if 0.1 <= r['recall'] < 0.4)
        very_low = sum(1 for r in results if r['recall'] < 0.1)
        
        # Print summary
        print(f"\n{'='*100}")
        print(f"FINAL SUMMARY")
        print(f"{'='*100}\n")
        
        print(f"🎯 MEAN RECALL@{k}: {mean_recall:.4f} ({mean_recall*100:.1f}%)")
        print(f"📊 Total Queries: {len(results)}")
        print(f"⚖️  Balanced: {balanced_count}/{len(results)} ({balance_rate:.1f}%)")
        
        print(f"\n📈 Recall Distribution:")
        print(f"   Perfect (100%):     {perfect:2d} queries")
        print(f"   High (70-99%):      {high:2d} queries")
        print(f"   Medium (40-69%):    {medium:2d} queries")
        print(f"   Low (10-39%):       {low:2d} queries")
        print(f"   Very Low (0-9%):    {very_low:2d} queries")
        
        # Identify worst performing queries
        print(f"\n🔍 WORST PERFORMING QUERIES:")
        sorted_results = sorted(results, key=lambda x: x['recall'])
        for i, r in enumerate(sorted_results[:3], 1):
            print(f"\n   {i}. Recall: {r['recall']:.1%}")
            print(f"      Query: {r['query'][:70]}...")
            print(f"      Matched: {r['matched_count']}/{r['total_ground_truth']}")
            print(f"      Top 3 missed:")
            for missed in r['missed_urls'][:3]:
                print(f"         - {missed['name']}")
        
        # Save detailed results
        summary = {
            'mean_recall': mean_recall,
            'total_queries': len(results),
            'balanced_count': balanced_count,
            'balance_rate': balance_rate,
            'distribution': {
                'perfect': perfect,
                'high': high,
                'medium': medium,
                'low': low,
                'very_low': very_low
            },
            'detailed_results': results
        }
        
        with open('detailed_evaluation_results.json', 'w') as f:
            json.dump(summary, f, indent=2)
        
        print(f"\n💾 Detailed results saved to: detailed_evaluation_results.json")
        
        return summary

    def generate_csv_predictions(self, output_path: str = "predictions.csv"):
        """Generate predictions in submission format"""
        
        logger.info(f"\n📝 Generating predictions CSV...")
        
        rows = []
        for query in self.ground_truth_urls.keys():
            result = self.recommender.recommend(query, top_k=10)
            recommendations = result.get('recommended_assessments', [])
            
            for rec in recommendations:
                rows.append({
                    'Query': query,
                    'Assessment_url': rec.get('url', '')
                })
        
        df = pd.DataFrame(rows)
        df.to_csv(output_path, index=False)
        
        logger.info(f"✅ Predictions saved to {output_path} ({len(df)} rows)\n")


def main():
    """Main evaluation"""
    
    print("\n🚀 DETAILED URL-BASED SHL EVALUATION")
    print("="*100)
    
    # Initialize recommender
    print("\n1️⃣ Initializing recommender...")
    recommender = SHLRecommender()
    
    if not recommender.initialize():
        print("❌ Failed to initialize recommender")
        return
    
    # Initialize evaluator
    print("\n2️⃣ Loading labeled data...")
    evaluator = DetailedURLEvaluator(
        recommender=recommender,
        labeled_data_path="Gen_AI Dataset.csv"
    )
    evaluator.load_labeled_data()
    
    # Run evaluation
    print("\n3️⃣ Running detailed evaluation...")
    summary = evaluator.evaluate_all(k=10)
    
    # Generate predictions
    print("\n4️⃣ Generating submission CSV...")
    evaluator.generate_csv_predictions("predictions.csv")
    
    print(f"\n{'='*100}")
    print(f"✅ EVALUATION COMPLETE!")
    print(f"{'='*100}\n")
    
    print(f"🎯 FINAL SCORE: {summary['mean_recall']:.4f} ({summary['mean_recall']*100:.1f}%)")
    
    if summary['mean_recall'] < 0.3:
        print("\n⚠️  CRITICAL: Very low recall. Major issues to fix!")
        print("   Check the MISSED assessments above to see patterns")
    elif summary['mean_recall'] < 0.6:
        print("\n📈 MODERATE: Room for significant improvement")
        print("   Focus on the worst performing queries")
    else:
        print("\n🎉 GOOD: Keep optimizing edge cases!")


if __name__ == "__main__":
    main()