#!/usr/bin/env python3
"""
ENHANCED SHL Recommender - Optimized for High Recall@10
Key improvements:
1. ✅ Exact keyword matching with heavy boosting
2. ✅ Duration filtering
3. ✅ Better technical skill extraction
4. ✅ Improved re-ranking weights
5. ✅ Query processor integration
"""

import json
import numpy as np
import faiss
import time
from pathlib import Path
from typing import List, Dict, Optional
import logging
import os
import pickle
import hashlib
import re
from dotenv import load_dotenv
import google.generativeai as genai

# Import the sophisticated query processor
from src.models.query_processor import EnhancedQueryProcessor, QueryProcessorIntegration

load_dotenv()
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class SHLRecommender:
    """Enhanced SHL Recommender optimized for high recall"""
    
    def __init__(self):
        self.assessments = []
        self.assessment_embeddings = None
        self.faiss_index = None
        
        # Cache settings
        self.cache_dir = Path("cache")
        self.cache_dir.mkdir(exist_ok=True)
        self.embeddings_cache_file = self.cache_dir / "assessment_embeddings.pkl"
        self.faiss_cache_file = self.cache_dir / "faiss_index.bin"
        self.query_cache = {}
        self.query_cache_file = self.cache_dir / "query_embeddings.pkl"
        
        # Gemini API setup
        self.gemini_api_key = os.getenv('GEMINI_API_KEY')
        if not self.gemini_api_key:
            raise ValueError("GEMINI_API_KEY not found")
        
        genai.configure(api_key=self.gemini_api_key)
        logger.info("✅ Gemini API configured")
        
        # Query processor - will be initialized after loading data
        self.query_processor = None
        self.query_integration = None
        
        # Build technical keyword database for exact matching
        self.technical_keywords = self._build_technical_keywords()
        
        self._load_query_cache()
    
    def _build_technical_keywords(self) -> List[str]:
        """Build comprehensive list of technical keywords for exact matching"""
        return [
            # Programming languages
            'java', 'javascript', 'python', 'c++', 'c#', 'ruby', 'php', 'swift', 'kotlin',
            'typescript', 'go', 'rust', 'scala', 'perl',
            
            # Web technologies
            'html', 'css', 'react', 'angular', 'vue', 'node', 'nodejs', 'express',
            'django', 'flask', 'spring', 'bootstrap', 'jquery',
            
            # Databases
            'sql', 'mysql', 'postgresql', 'oracle', 'mongodb', 'redis', 'cassandra',
            'dynamodb', 'sqlite',
            
            # Cloud & DevOps
            'aws', 'azure', 'gcp', 'docker', 'kubernetes', 'jenkins', 'terraform',
            'ansible', 'git', 'ci/cd', 'devops',
            
            # Testing
            'selenium', 'junit', 'pytest', 'jest', 'testing', 'qa', 'automation',
            
            # Data & Analytics
            'excel', 'tableau', 'powerbi', 'pandas', 'numpy', 'spark', 'hadoop',
            'etl', 'analytics',
            
            # Other tools
            'salesforce', 'sap', 'jira', 'confluence', 'photoshop', 'illustrator',
            'autocad', 'solidworks'
        ]
    
    def _load_query_cache(self):
        """Load query embeddings cache"""
        try:
            if self.query_cache_file.exists():
                with open(self.query_cache_file, 'rb') as f:
                    self.query_cache = pickle.load(f)
                logger.info(f"✅ Loaded {len(self.query_cache)} cached query embeddings")
        except Exception as e:
            logger.error(f"❌ Failed to load query cache: {e}")
            self.query_cache = {}
    
    def _save_query_cache(self):
        """Save query embeddings cache"""
        try:
            with open(self.query_cache_file, 'wb') as f:
                pickle.dump(self.query_cache, f)
        except Exception as e:
            logger.error(f"❌ Failed to save query cache: {e}")
    
    def load_shl_data(self, data_path: str = "data/raw/shl_assessments_377_complete.json"):
        """Load SHL assessments data and initialize query processor"""
        try:
            logger.info(f"📊 Loading SHL data from {data_path}")
            
            with open(data_path, 'r', encoding='utf-8') as f:
                self.assessments = json.load(f)
            
            logger.info(f"✅ Loaded {len(self.assessments)} SHL assessments")
            
            # Initialize query processor with assessment data for dynamic learning
            logger.info("🧠 Initializing sophisticated query processor...")
            self.query_processor = EnhancedQueryProcessor(assessment_data=self.assessments)
            self.query_integration = QueryProcessorIntegration(self.query_processor)
            logger.info("✅ Query processor initialized with domain learning")
            
            return True
            
        except Exception as e:
            logger.error(f"❌ Data loading failed: {e}")
            return False
    
    def create_assessment_texts(self):
        """Create semantic-rich text WITHOUT keyword duplication"""
        texts = []
        
        for assessment in self.assessments:
            parts = []
            
            # Name (once, naturally)
            if assessment.get('name'):
                parts.append(assessment['name'])
            
            # Test types (once, naturally integrated)
            if assessment.get('test_type'):
                test_type_text = "Assessment type: " + ", ".join(assessment['test_type'])
                parts.append(test_type_text)
            
            # Description (full semantic content)
            if assessment.get('description'):
                parts.append(assessment['description'])
            
            # Additional metadata as natural sentences
            if assessment.get('duration'):
                parts.append(f"Duration is {assessment['duration']} minutes")
            
            if assessment.get('adaptive_support') == 'Yes':
                parts.append("Supports adaptive testing")
            
            # Create natural, semantic text
            combined_text = '. '.join(parts)
            texts.append(combined_text)
        
        return texts
    
    def get_gemini_embeddings(self, texts: List[str], batch_size: int = 50) -> np.ndarray:
        """Get embeddings from Gemini API"""
        all_embeddings = []
        
        logger.info(f"🧠 Getting Gemini embeddings for {len(texts)} texts")
        
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            
            try:
                batch_embeddings = []
                
                for text in batch:
                    result = genai.embed_content(
                        model="models/text-embedding-004",
                        content=text,
                        task_type="retrieval_document"
                    )
                    
                    embedding = np.array(result['embedding'])
                    batch_embeddings.append(embedding)
                    time.sleep(0.1)
                
                batch_embeddings = np.array(batch_embeddings)
                all_embeddings.append(batch_embeddings)
                
                logger.info(f"✅ Processed batch {i//batch_size + 1}/{(len(texts)-1)//batch_size + 1}")
                time.sleep(1.0)
                
            except Exception as e:
                logger.error(f"❌ Gemini embedding failed for batch {i}: {e}")
                fallback_embeddings = np.random.randn(len(batch), 768) * 0.1
                all_embeddings.append(fallback_embeddings)
        
        if not all_embeddings:
            return np.random.randn(len(texts), 768) * 0.1
            
        final_embeddings = np.vstack(all_embeddings)
        logger.info(f"✅ Generated {final_embeddings.shape[0]} embeddings")
        
        return final_embeddings
    
    def build_vector_index(self):
        """Build FAISS index with caching"""
        try:
            logger.info("🔧 Building vector index...")
            start_time = time.time()
            
            # Try cache first
            if self._load_cached_embeddings():
                logger.info(f"⚡ Loaded from cache in {time.time() - start_time:.2f}s")
                return True
            
            # Generate embeddings
            texts = self.create_assessment_texts()
            embeddings = self.get_gemini_embeddings(texts)
            
            self.assessment_embeddings = embeddings
            
            # Build FAISS index
            self.faiss_index = faiss.IndexFlatIP(embeddings.shape[1])
            
            normalized_embeddings = embeddings.copy().astype(np.float32)
            normalized_embeddings = np.ascontiguousarray(normalized_embeddings)
            faiss.normalize_L2(normalized_embeddings)
            self.faiss_index.add(normalized_embeddings)
            
            # Save to cache
            self._save_embeddings_cache()
            
            logger.info(f"✅ Vector index built in {time.time() - start_time:.2f}s")
            return True
            
        except Exception as e:
            logger.error(f"❌ Vector index building failed: {e}")
            return False
    
    def _load_cached_embeddings(self) -> bool:
        """Load cached embeddings"""
        try:
            if not self.embeddings_cache_file.exists() or not self.faiss_cache_file.exists():
                return False
            
            with open(self.embeddings_cache_file, 'rb') as f:
                cache_data = pickle.load(f)
            
            current_hash = self._get_data_hash()
            if cache_data.get('data_hash') != current_hash:
                logger.info("🔄 Data changed, cache invalid")
                return False
            
            self.assessment_embeddings = cache_data['embeddings']
            self.faiss_index = faiss.read_index(str(self.faiss_cache_file))
            
            return True
            
        except Exception as e:
            logger.error(f"❌ Failed to load cache: {e}")
            return False
    
    def _save_embeddings_cache(self):
        """Save embeddings to cache"""
        try:
            cache_data = {
                'embeddings': self.assessment_embeddings,
                'data_hash': self._get_data_hash(),
                'timestamp': time.time()
            }
            
            with open(self.embeddings_cache_file, 'wb') as f:
                pickle.dump(cache_data, f)
            
            faiss.write_index(self.faiss_index, str(self.faiss_cache_file))
            
        except Exception as e:
            logger.error(f"❌ Failed to save cache: {e}")
    
    def _get_data_hash(self) -> str:
        """Get hash of assessment data"""
        data_str = json.dumps(self.assessments, sort_keys=True)
        return hashlib.md5(data_str.encode()).hexdigest()
    
    def get_query_embedding(self, query: str) -> np.ndarray:
        """Get query embedding with caching"""
        query_hash = hashlib.md5(query.encode()).hexdigest()
        
        if query_hash in self.query_cache:
            logger.info("⚡ Using cached query embedding")
            return self.query_cache[query_hash]
        
        try:
            result = genai.embed_content(
                model="models/text-embedding-004",
                content=query,
                task_type="retrieval_query"
            )
            
            embedding = np.array(result['embedding'], dtype=np.float32).reshape(1, -1)
            self.query_cache[query_hash] = embedding
            
            if len(self.query_cache) % 10 == 0:
                self._save_query_cache()
            
            return embedding
            
        except Exception as e:
            logger.error(f"❌ Query embedding failed: {e}")
            dim = self.assessment_embeddings.shape[1] if self.assessment_embeddings is not None else 768
            return np.random.randn(1, dim).astype(np.float32) * 0.1
    
    def extract_explicit_keywords(self, query: str) -> List[str]:
        """Extract explicit technical keywords from query"""
        query_lower = query.lower()
        found_keywords = []
        
        for keyword in self.technical_keywords:
            # Use word boundaries for exact matching
            pattern = r'\b' + re.escape(keyword) + r'\b'
            if re.search(pattern, query_lower):
                found_keywords.append(keyword)
        
        return found_keywords
    
    def extract_duration_constraint(self, query: str) -> Optional[int]:
        """Extract duration constraint from query (in minutes)"""
        query_lower = query.lower()
        
        # Pattern 1: "40 minutes", "1 hour", "90 mins"
        patterns = [
            (r'(\d+)\s*(?:minutes?|mins?)', 1),
            (r'(\d+)\s*(?:hours?|hrs?)', 60),
            (r'(\d+)[-\s]*(\d+)\s*(?:hours?|hrs?)', 60),  # "1-2 hours"
        ]
        
        for pattern, multiplier in patterns:
            match = re.search(pattern, query_lower)
            if match:
                if '[-\s]*(\d+)' in pattern:
                    # Range: take the max
                    return int(match.group(2)) * multiplier
                else:
                    return int(match.group(1)) * multiplier
        
        return None
    
    def search_assessments(self, query: str, k: int = 30) -> List[Dict]:
        """Search for relevant assessments (fetch more for re-ranking)"""
        
        query_embedding = self.get_query_embedding(query)
        query_embedding = query_embedding.astype(np.float32)
        query_embedding = np.ascontiguousarray(query_embedding)
        faiss.normalize_L2(query_embedding)
        
        scores, indices = self.faiss_index.search(query_embedding, k)
        
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < len(self.assessments):
                result = self.assessments[idx].copy()
                result['similarity_score'] = float(score)
                results.append(result)
        
        return results
    
    def apply_smart_reranking(self, results: List[Dict], processed_query: Dict, 
                            explicit_keywords: List[str], max_duration: Optional[int]) -> List[Dict]:
        """ENHANCED: Re-rank with exact keyword matching and duration filtering"""
        
        intent = processed_query['intent']
        
        logger.info(f"🔍 Re-ranking with {len(explicit_keywords)} explicit keywords")
        
        # Add relevance scores
        for result in results:
            name_lower = result.get('name', '').lower()
            desc_lower = result.get('description', '').lower()
            combined = name_lower + ' ' + desc_lower
            
            # SCORE 1: Exact keyword matching (CRITICAL - highest weight)
            exact_keyword_score = 0.0
            for keyword in explicit_keywords:
                if keyword in name_lower:
                    exact_keyword_score += 0.5  # Very high boost for name match
                    logger.debug(f"  ✓ Keyword '{keyword}' in name: {result.get('name', '')}")
                elif keyword in desc_lower:
                    exact_keyword_score += 0.25  # Good boost for description match
            
            # SCORE 2: Skill matching from query processor
            skill_score = 0.0
            all_skills = ([s.skill.lower() for s in intent.technical_skills] + 
                         [s.skill.lower() for s in intent.behavioral_skills])
            
            for skill in all_skills:
                if skill in name_lower:
                    skill_score += 0.3
                elif skill in desc_lower:
                    skill_score += 0.15
            
            # SCORE 3: Domain relevance
            domain_score = 0.0
            for domain in intent.domain_context:
                if domain.lower() in name_lower or domain.lower() in desc_lower:
                    domain_score += 0.2
            
            # SCORE 4: Test type alignment
            test_type_score = 0.0
            test_types_str = ' '.join(result.get('test_type', [])).lower()
            
            if intent.balance_required:
                # For balanced queries, reward diversity
                has_technical = any(word in test_types_str for word in 
                                  ['knowledge', 'skills', 'ability'])
                has_behavioral = any(word in test_types_str for word in 
                                   ['personality', 'behavior', 'competencies'])
                
                if has_technical and has_behavioral:
                    test_type_score = 0.3
                elif has_technical:
                    test_type_score = 0.15 * intent.technical_priority
                elif has_behavioral:
                    test_type_score = 0.15 * intent.behavioral_priority
            else:
                # For focused queries, reward primary type
                if intent.technical_priority > intent.behavioral_priority:
                    if any(word in test_types_str for word in 
                          ['knowledge', 'skills', 'ability']):
                        test_type_score = 0.3
                else:
                    if any(word in test_types_str for word in 
                          ['personality', 'behavior', 'competencies']):
                        test_type_score = 0.3
            
            # SCORE 5: Duration penalty
            duration_penalty = 0.0
            if max_duration:
                assessment_duration = result.get('duration', 0)
                if assessment_duration > 0:
                    if assessment_duration <= max_duration:
                        duration_penalty = 0.1  # Slight bonus for meeting duration
                    elif assessment_duration <= max_duration * 1.2:
                        duration_penalty = 0.0  # Neutral if slightly over
                    else:
                        duration_penalty = -0.2  # Penalty for too long
            
            # COMBINED RELEVANCE SCORE
            # Key change: Reduce embedding weight, increase keyword/skill weights
            relevance_score = (
                result['similarity_score'] * 0.2 +  # Reduced from 0.4
                exact_keyword_score +  # Up to 0.5+ per keyword
                skill_score +  # Up to 0.3+ per skill
                domain_score +  # Up to 0.2 per domain
                test_type_score +  # Up to 0.3
                duration_penalty  # -0.2 to +0.1
            )
            
            result['relevance_score'] = relevance_score
            result['score_breakdown'] = {
                'embedding': result['similarity_score'] * 0.2,
                'keywords': exact_keyword_score,
                'skills': skill_score,
                'domain': domain_score,
                'test_type': test_type_score,
                'duration': duration_penalty
            }
        
        # Sort by relevance score
        results.sort(key=lambda x: x.get('relevance_score', 0), reverse=True)
        
        # Log top results for debugging
        logger.info(f"🏆 Top 5 after re-ranking:")
        for i, r in enumerate(results[:5], 1):
            logger.info(f"  {i}. {r.get('name', '')} (score: {r.get('relevance_score', 0):.3f})")
        
        return results
    
    def apply_dynamic_balance(self, results: List[Dict], processed_query: Dict) -> List[Dict]:
        """Dynamic balance logic that handles imbalanced data"""
        
        intent = processed_query['intent']
        
        if not intent.balance_required:
            logger.info(f"🎯 Single focus - returning top {min(10, len(results))} results")
            return results[:10]
        
        logger.info("🎯 Applying DYNAMIC balance logic")
        
        # Categorize results
        technical_assessments = []
        behavioral_assessments = []
        
        for result in results:
            test_types_str = ' '.join(result.get('test_type', [])).lower()
            name_lower = result.get('name', '').lower()
            
            is_technical = any(word in test_types_str or word in name_lower for word in 
                             ['knowledge', 'skills', 'ability', 'aptitude', 'programming', 
                              'technical', 'engineering', 'database', 'java', 'python'])
            
            is_behavioral = any(word in test_types_str or word in name_lower for word in 
                              ['personality', 'behavior', 'competencies', 'opq', 
                               'interpersonal', 'communication', 'leadership'])
            
            if is_behavioral:
                behavioral_assessments.append(result)
            elif is_technical:
                technical_assessments.append(result)
            else:
                # Default to technical if unclear
                technical_assessments.append(result)
        
        # DYNAMIC ratio based on priority weights and availability
        target_technical = int(intent.technical_priority * 10)
        target_behavioral = int(intent.behavioral_priority * 10)
        
        # Adjust based on availability
        available_behavioral = len(behavioral_assessments)
        available_technical = len(technical_assessments)
        
        if available_behavioral < target_behavioral:
            actual_behavioral = min(available_behavioral, max(3, target_behavioral))
            actual_technical = 10 - actual_behavioral
        elif available_technical < target_technical:
            actual_technical = min(available_technical, max(3, target_technical))
            actual_behavioral = 10 - actual_technical
        else:
            actual_technical = target_technical
            actual_behavioral = target_behavioral
        
        # Build balanced results
        balanced = []
        balanced.extend(technical_assessments[:actual_technical])
        balanced.extend(behavioral_assessments[:actual_behavioral])
        
        # If still not 10, fill with best remaining
        if len(balanced) < 10:
            remaining = [r for r in results if r not in balanced]
            balanced.extend(remaining[:10 - len(balanced)])
        
        final_technical = sum(1 for r in balanced 
                            if any(w in ' '.join(r.get('test_type', [])).lower() 
                                  for w in ['knowledge', 'skills']))
        final_behavioral = sum(1 for r in balanced 
                             if any(w in ' '.join(r.get('test_type', [])).lower() 
                                   for w in ['personality', 'behavior']))
        
        logger.info(f"📊 Dynamic balance: {final_technical} technical, {final_behavioral} behavioral")
        
        return balanced[:10]
    
    def recommend(self, query: str, top_k: int = 10) -> Dict:
        """MAIN: Enhanced recommendation with all optimizations"""
        
        try:
            logger.info(f"🎯 Processing: '{query[:80]}...'")
            start_time = time.time()
            
            # STEP 1: Extract explicit keywords and constraints
            explicit_keywords = self.extract_explicit_keywords(query)
            max_duration = self.extract_duration_constraint(query)
            
            logger.info(f"🔑 Found {len(explicit_keywords)} explicit keywords: {explicit_keywords}")
            if max_duration:
                logger.info(f"⏱️ Duration constraint: {max_duration} minutes")
            
            # STEP 2: Use sophisticated query processor
            processed_query = self.query_processor.process_query(query)
            intent = processed_query['intent']
            
            logger.info(f"✅ Query analyzed: balance={intent.balance_required}, "
                       f"tech_priority={intent.technical_priority:.2f}, "
                       f"behav_priority={intent.behavioral_priority:.2f}")
            
            # STEP 3: Semantic search (fetch more for re-ranking)
            search_results = self.search_assessments(query, k=50)  # Increased from 30
            
            # STEP 4: Enhanced re-ranking with keyword matching
            reranked_results = self.apply_smart_reranking(
                search_results, processed_query, explicit_keywords, max_duration
            )
            
            # STEP 5: Apply dynamic balance logic
            final_results = self.apply_dynamic_balance(reranked_results, processed_query)
            
            # Format response
            recommended_assessments = []
            for result in final_results:
                assessment = {
                    'url': result.get('url', ''),
                    'name': result.get('name', ''),
                    'adaptive_support': result.get('adaptive_support', 'No'),
                    'description': result.get('description', ''),
                    'duration': result.get('duration', 0),
                    'remote_support': result.get('remote_support', 'No'),
                    'test_type': result.get('test_type', [])
                }
                recommended_assessments.append(assessment)
            
            logger.info(f"✅ Completed in {time.time() - start_time:.2f}s")
            logger.info(f"📊 Returned {len(recommended_assessments)} recommendations")
            
            return {
                'recommended_assessments': recommended_assessments
            }
            
        except Exception as e:
            logger.error(f"❌ Recommendation failed: {e}")
            import traceback
            traceback.print_exc()
            
            return {
                'recommended_assessments': [{
                    'url': 'https://www.shl.com/solutions/products/product-catalog/',
                    'name': 'SHL Product Catalog',
                    'adaptive_support': 'No',
                    'description': 'Browse the full catalog',
                    'duration': 0,
                    'remote_support': 'Yes',
                    'test_type': ['General']
                }]
            }
    
    def initialize(self) -> bool:
        """Initialize complete system"""
        
        logger.info("🚀 Initializing ENHANCED SHL Recommender System")
        
        steps = [
            ("Loading SHL data + Query Processor", self.load_shl_data),
            ("Building vector index", self.build_vector_index)
        ]
        
        for step_name, step_func in steps:
            logger.info(f"⏳ {step_name}...")
            if not step_func():
                logger.error(f"❌ Failed at: {step_name}")
                return False
        
        logger.info("✅ System initialized successfully!")
        return True
    
    def clear_cache(self):
        """Clear all caches"""
        try:
            if self.embeddings_cache_file.exists():
                self.embeddings_cache_file.unlink()
            if self.faiss_cache_file.exists():
                self.faiss_cache_file.unlink()
            if self.query_cache_file.exists():
                self.query_cache_file.unlink()
            
            self.query_cache = {}
            logger.info("🗑️ Cleared all caches")
            
        except Exception as e:
            logger.error(f"❌ Failed to clear cache: {e}")
    
    def __del__(self):
        """Cleanup"""
        try:
            if hasattr(self, 'query_cache') and self.query_cache:
                self._save_query_cache()
        except:
            pass


if __name__ == "__main__":
    
    recommender = SHLRecommender()
    
    if recommender.initialize():
        
        test_queries = [
            "Java developer who can collaborate with business teams",
            "Senior Data Analyst with SQL, Excel and Python expertise",
            "QA Engineer with Selenium, Java, and SQL - 1 hour assessment",
        ]
        
        for query in test_queries:
            print(f"\n{'='*60}")
            print(f"Query: {query}")
            print('='*60)
            
            result = recommender.recommend(query)
            assessments = result.get('recommended_assessments', [])
            
            for i, assessment in enumerate(assessments[:5], 1):
                print(f"{i}. {assessment['name']}")
                print(f"   Types: {assessment['test_type']}")
                print(f"   Duration: {assessment['duration']} mins")
                print()
    
    else:
        print("❌ Failed to initialize")