import pandas as pd
import numpy as np
import gradio as gr
import ollama
from sentence_transformers import SentenceTransformer
from typing import Dict, List, Optional, TypedDict, Annotated, Generator
import warnings
from langgraph.graph import StateGraph, END
from langchain_core.messages import BaseMessage
import operator
import asyncio
import PyPDF2
import os
import re
from io import StringIO
warnings.filterwarnings('ignore')

# Define the state for our agent
class EmailGenerationState(TypedDict):
    region: str
    raw_data: pd.DataFrame
    regional_stats: Dict
    complete_doctors: pd.DataFrame
    incomplete_doctors: List[str]
    doctor_results: List[Dict]
    current_doctor: Optional[Dict]
    current_priority_score: float
    current_top_topic: str
    current_rag_content: str
    current_email: str
    current_judgment: Dict
    final_output: str
    errors: List[str]
    progress_updates: List[str]

class LangGraphEmailAgent:
    def __init__(self):
        self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
        self.required_fields = ['region', 'specialty', 'patients_last_12m', 'publications', 'clinical_trials']
        self.rag_content = self._load_rag_content_from_pdf()
        self.graph = self._build_graph()
        
    def _load_rag_content_from_pdf(self):
        """Load RAG content from PDF file"""
        try:
            # Check if PDF exists
            pdf_path = 'doctor_rag_dummy_content.pdf'
            if not os.path.exists(pdf_path):
                print("⚠️ PDF file not found, using fallback content")
                return self._get_fallback_rag_content()
            
            # Extract text from PDF
            with open(pdf_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                text_content = ""
                for page in pdf_reader.pages:
                    text_content += page.extract_text() + "\n"
            
            # Process and organize content by topics
            rag_content = self._process_pdf_content(text_content)
            print(f"✓ Successfully loaded RAG content from PDF: {len(rag_content)} topics")
            return rag_content
            
        except Exception as e:
            print(f"⚠️ Error loading PDF content: {str(e)}, using fallback")
            return self._get_fallback_rag_content()
    
    def _get_fallback_rag_content(self):
        """Fallback RAG content if PDF is not available"""
        return {
            'MOA X': "Drug X selectively inhibits Enzyme Y, reducing inflammatory mediators with minimal side effects. Clinical studies show onset within 3-5 days with sustained efficacy over 12 weeks. Mechanism involves selective COX-2 inhibition while preserving gastric protective COX-1 pathways.",
            'Clinical Trial B': "Phase III randomized controlled trial with 500 patients demonstrated 45% symptom reduction at 8 weeks compared to placebo (p<0.001). Safety profile showed minimal adverse events with no serious drug-related complications. Long-term follow-up confirmed sustained benefits.",
            'New Drug A': "Dual-action formula combining Drug X and Drug Z for synergistic therapeutic effects. Once-daily dosing improves patient compliance. Pharmacokinetic studies show optimal bioavailability and minimal drug interactions. Recommended for moderate to severe cases.",
            'Treatment Guidelines': "Latest evidence-based guidelines recommend step-wise approach: initial NSAIDs for mild symptoms, progression to Drug X for moderate cases with liver enzyme monitoring. Consider combination therapy for refractory cases. Regular assessment every 4-6 weeks.",
            'Side Effects Mgmt': "Common side effects include mild nausea (15%) and dizziness (8%). Management strategies: take with food, start with lower doses, monitor liver enzymes monthly. Contraindicated in severe hepatic impairment. Patient education on warning signs essential."
        }
    
    def _process_pdf_content(self, text_content: str):
        """Process PDF content and organize by topics"""
        # Split content into sections based on common medical topics
        sections = {
            'MOA X': [],
            'Clinical Trial B': [],  
            'New Drug A': [],
            'Treatment Guidelines': [],
            'Side Effects Mgmt': []
        }
        
        # Simple keyword-based content organization
        lines = text_content.split('\n')
        current_section = None
        
        for line in lines:
            line = line.strip()
            if not line:
                continue
                
            # Identify section based on keywords
            if any(keyword in line.lower() for keyword in ['mechanism', 'moa', 'action']):
                current_section = 'MOA X'
            elif any(keyword in line.lower() for keyword in ['trial', 'study', 'clinical']):
                current_section = 'Clinical Trial B'
            elif any(keyword in line.lower() for keyword in ['drug', 'medication', 'treatment']):
                current_section = 'New Drug A'
            elif any(keyword in line.lower() for keyword in ['guideline', 'recommendation', 'protocol']):
                current_section = 'Treatment Guidelines'
            elif any(keyword in line.lower() for keyword in ['side effect', 'adverse', 'safety']):
                current_section = 'Side Effects Mgmt'
            
            if current_section and len(line) > 20:  # Only add substantial content
                sections[current_section].append(line)
        
        # Convert to final format
        rag_content = {}
        for topic, content_list in sections.items():
            if content_list:
                rag_content[topic] = ' '.join(content_list[:3])  # Take first 3 relevant sentences
            else:
                # Use fallback if no content found for topic
                rag_content[topic] = self._get_fallback_rag_content()[topic]
        
        return rag_content
    
    def _build_graph(self):
        """Build the LangGraph workflow"""
        workflow = StateGraph(EmailGenerationState)
        
        # Add nodes
        workflow.add_node("validate_region", self.validate_region_node)
        workflow.add_node("load_data", self.load_data_node)
        workflow.add_node("compute_stats", self.compute_stats_node)
        workflow.add_node("check_completeness", self.check_completeness_node)
        workflow.add_node("process_doctors_batch", self.process_doctors_batch_node)
        workflow.add_node("process_incomplete_doctors", self.process_incomplete_doctors_node)
        workflow.add_node("compile_results", self.compile_results_node)
        
        # Define the flow
        workflow.set_entry_point("validate_region")
        
        workflow.add_edge("validate_region", "load_data")
        workflow.add_edge("load_data", "compute_stats")
        workflow.add_edge("compute_stats", "check_completeness")
        workflow.add_edge("check_completeness", "process_doctors_batch")
        workflow.add_edge("process_doctors_batch", "process_incomplete_doctors")
        workflow.add_edge("process_incomplete_doctors", "compile_results")
        workflow.add_edge("compile_results", END)
        
        return workflow.compile()
    
    # Node implementations
    def validate_region_node(self, state: EmailGenerationState) -> EmailGenerationState:
        """Validate the selected region"""
        try:
            df = pd.read_csv('doctor_data_full.csv')
            available_regions = df['region'].unique().tolist()
            
            if state['region'] not in available_regions:
                state['errors'].append(f"Region '{state['region']}' not found. Available: {available_regions}")
                return state
                
            progress_msg = f"✓ Region '{state['region']}' validated successfully"
            print(progress_msg)
            state['progress_updates'].append(progress_msg)
            return state
        except Exception as e:
            error_msg = f"Validation error: {str(e)}"
            state['errors'].append(error_msg)
            state['progress_updates'].append(f"❌ {error_msg}")
            return state
    
    def load_data_node(self, state: EmailGenerationState) -> EmailGenerationState:
        """Load and filter data for the region"""
        try:
            df = pd.read_csv('doctor_data_full.csv')
            state['raw_data'] = df[df['region'] == state['region']]
            progress_msg = f"✓ Loaded {len(state['raw_data'])} records for region {state['region']}"
            print(progress_msg)
            state['progress_updates'].append(progress_msg)
            return state
        except Exception as e:
            error_msg = f"Data loading error: {str(e)}"
            state['errors'].append(error_msg)
            state['progress_updates'].append(f"❌ {error_msg}")
            return state
    
    def compute_stats_node(self, state: EmailGenerationState) -> EmailGenerationState:
        """Compute regional statistics"""
        try:
            df = state['raw_data']
            stats = {
                'total_doctors': df['doctor_id'].nunique(),
                'specialties': df['specialty'].nunique(),
                'avg_patients': df['patients_last_12m'].mean(),
                'total_emails_sent': df['emails_sent_topic'].sum(),
                'avg_open_rate': df['emails_opened_topic'].sum() / max(1, df['emails_sent_topic'].sum())
            }
            state['regional_stats'] = stats
            progress_msg = f"✓ Computed stats: {stats['total_doctors']} doctors, {stats['specialties']} specialties"
            print(progress_msg)
            state['progress_updates'].append(progress_msg)
            return state
        except Exception as e:
            error_msg = f"Stats computation error: {str(e)}"
            state['errors'].append(error_msg)
            state['progress_updates'].append(f"❌ {error_msg}")
            return state
    
    def check_completeness_node(self, state: EmailGenerationState) -> EmailGenerationState:
        """Check data completeness"""
        try:
            df = state['raw_data']
            complete_doctors = df.dropna(subset=self.required_fields).groupby('doctor_id').first().reset_index()
            incomplete_doctors = list(set(df['doctor_id'].unique()) - set(complete_doctors['doctor_id'].unique()))
            
            state['complete_doctors'] = complete_doctors
            state['incomplete_doctors'] = incomplete_doctors
            state['doctor_results'] = []
            
            progress_msg = f"✓ Found {len(complete_doctors)} complete, {len(incomplete_doctors)} incomplete doctors"
            print(progress_msg)
            state['progress_updates'].append(progress_msg)
            return state
        except Exception as e:
            error_msg = f"Completeness check error: {str(e)}"
            state['errors'].append(error_msg)
            state['progress_updates'].append(f"❌ {error_msg}")
            return state
    
    def process_doctors_batch_node(self, state: EmailGenerationState) -> EmailGenerationState:
        """Process all complete doctors in batch with detailed individual processing"""
        try:
            complete_doctors = state['complete_doctors']
            total_doctors = len(complete_doctors)
            
            progress_msg = f"✓ Starting batch processing of {total_doctors} complete doctors"
            print(progress_msg)
            state['progress_updates'].append(progress_msg)
            
            # Process each doctor individually with detailed logging
            for index, doctor_row in complete_doctors.iterrows():
                doctor = doctor_row.to_dict()
                doctor_num = index + 1
                
                # Detailed progress for each doctor
                doctor_progress = f"  📋 [{doctor_num}/{total_doctors}] Processing Dr. {doctor['doctor_id']} ({doctor['specialty']})"
                print(doctor_progress)
                state['progress_updates'].append(doctor_progress)
                
                # Step 1: Calculate priority score
                priority_score = self._calculate_priority_score(doctor, state['raw_data'])
                priority_msg = f"    ⭐ Priority Score: {priority_score:.3f}"
                print(priority_msg)
                state['progress_updates'].append(priority_msg)
                
                # Step 2: Get top topic
                top_topic = self._get_top_topic(doctor['doctor_id'], state['raw_data'])
                topic_msg = f"    🎯 Top Topic: {top_topic}"
                print(topic_msg)
                state['progress_updates'].append(topic_msg)
                
                # Step 3: Retrieve RAG content
                rag_content = self.rag_content.get(top_topic, "General medical information available.")
                rag_msg = f"    📚 RAG Content Retrieved: {len(rag_content)} characters"
                print(rag_msg)
                state['progress_updates'].append(rag_msg)
                
                # Step 4: Generate email
                email_msg = f"    ✍️  Generating personalized email..."
                print(email_msg)
                state['progress_updates'].append(email_msg)
                email = self._generate_email(doctor, rag_content, priority_score)
                
                # Step 5: Judge email quality
                judgment_msg = f"    🤖 Evaluating email quality..."
                print(judgment_msg)
                state['progress_updates'].append(judgment_msg)
                judgment = self._judge_email(email, doctor)
                
                # Step 6: Store comprehensive result
                result = {
                    'doctor_id': doctor['doctor_id'],
                    'doctor_name': f"Dr. {doctor['doctor_id']}",
                    'specialty': doctor['specialty'],
                    'patients_count': doctor['patients_last_12m'],
                    'publications': doctor['publications'],
                    'clinical_trials': doctor['clinical_trials'],
                    'priority_score': priority_score,
                    'top_topic': top_topic,
                    'email_score': judgment['score'],
                    'reasoning': judgment['reasoning'],
                    'email': email,  # Complete email content
                    'rag_content_used': rag_content[:100] + "..." if len(rag_content) > 100 else rag_content
                }
                state['doctor_results'].append(result)
                
                completion_msg = f"    ✅ Dr. {doctor['doctor_id']} completed (Score: {judgment['score']}/100)"
                print(completion_msg)
                state['progress_updates'].append(completion_msg)
                state['progress_updates'].append("")  # Add spacing
            
            batch_complete_msg = f"🎉 Batch processing completed! {total_doctors} doctors processed successfully"
            print(batch_complete_msg)
            state['progress_updates'].append(batch_complete_msg)
            return state
            
        except Exception as e:
            error_msg = f"Batch processing error: {str(e)}"
            state['errors'].append(error_msg)
            state['progress_updates'].append(f"❌ {error_msg}")
            return state
    
    def _calculate_priority_score(self, doctor: Dict, df: pd.DataFrame) -> float:
        """Helper method to calculate priority score"""
        try:
            # Calculate open rate
            doctor_data = df[df['doctor_id'] == doctor['doctor_id']]
            total_sent = doctor_data['emails_sent_topic'].sum()
            total_opened = doctor_data['emails_opened_topic'].sum()
            open_rate = total_opened / max(1, total_sent)
            
            # Normalize values
            max_patients = df['patients_last_12m'].max()
            max_calls = df['calls_made'].max()
            max_presentations = df['presentations_shown'].max()
            
            normalized_patients = doctor['patients_last_12m'] / max(1, max_patients)
            normalized_calls = doctor['calls_made'] / max(1, max_calls)
            normalized_presentations = doctor['presentations_shown'] / max(1, max_presentations)
            
            # Academic factor
            academic_factor = min(1.0, (doctor['publications'] + doctor['clinical_trials']) / 10)
            
            priority_score = (0.35 * open_rate + 
                            0.25 * normalized_patients + 
                            0.15 * normalized_calls + 
                            0.15 * normalized_presentations + 
                            0.10 * academic_factor)
            
            # Ensure score is between 0 and 1
            priority_score = max(0.0, min(1.0, priority_score))
            
            return priority_score
        except Exception as e:
            return 0.5  # default score
    
    def _get_top_topic(self, doctor_id: str, df: pd.DataFrame) -> str:
        """Helper method to get top topic"""
        try:
            doctor_topics = df[df['doctor_id'] == doctor_id]
            if len(doctor_topics) > 0:
                max_idx = doctor_topics['emails_sent_topic'].idxmax()
                top_topic = doctor_topics.loc[max_idx, 'topic']
                return top_topic
            else:
                return 'Treatment Guidelines'
        except Exception as e:
            return 'Treatment Guidelines'  # fallback
    
    def _generate_email(self, doctor: Dict, rag_content: str, priority_score: float) -> str:
        """Helper method to generate email"""
        try:
            # Try LLM generation first
            try:
                if priority_score > 0.6:
                    prompt = f"""Generate a scientific, evidence-based email for a healthcare professional:
                    
                    Doctor: {doctor['doctor_id']} ({doctor['specialty']})
                    Patients: {doctor['patients_last_12m']}
                    Publications: {doctor['publications']}
                    Clinical Context: {rag_content}
                    
                    Make it professional, scientific, and focus on clinical evidence. Under 200 words.
                    Include subject line, proper greeting, body with clinical insights, and professional closing."""
                else:
                    prompt = f"""Generate a patient-centric email for a healthcare professional:
                    
                    Doctor: {doctor['doctor_id']} ({doctor['specialty']})
                    Patients: {doctor['patients_last_12m']}
                    Medical Context: {rag_content}
                    
                    Focus on patient outcomes and practical applications. Under 200 words.
                    Include subject line, proper greeting, body with practical insights, and professional closing."""
                
                response = ollama.generate(model='mistral', prompt=prompt)
                return response['response']
            except:
                # Fallback to enhanced template
                return f"""Subject: Latest Clinical Insights for {doctor['specialty']} Practice

Dear Dr. {doctor['doctor_id']},

I hope this message finds you well. Based on your specialization in {doctor['specialty']} and your experience treating {doctor['patients_last_12m']} patients annually, I wanted to share some relevant clinical insights that may support your practice.

{rag_content}

Given your {doctor['publications']} publications and involvement in {doctor['clinical_trials']} clinical trials, I believe these evidence-based approaches align with your commitment to advancing patient care.

We would welcome the opportunity to discuss how these insights might benefit your patients and practice. Please let me know if you would like additional information or would be interested in a brief consultation.

Thank you for your continued dedication to excellent patient care.

Best regards,
Medical Affairs Team
Clinical Solutions Division"""
        except Exception as e:
            return f"""Subject: Medical Update for Dr. {doctor['doctor_id']}

Dear Dr. {doctor['doctor_id']},

Thank you for your continued dedication to patient care in {doctor.get('specialty', 'your specialty')}. 

We wanted to reach out with updates that may be relevant to your practice. Your expertise in treating patients is valued, and we hope to support your clinical work.

Best regards,
Medical Team"""
    
    def _judge_email(self, email: str, doctor: Dict) -> Dict:
        """Helper method to judge email quality"""
        try:
            try:
                judge_prompt = f"""Evaluate this medical email on a scale of 0-100:
                
                Email: {email}
                Doctor Specialty: {doctor['specialty']}
                
                Rate on: relevance, professionalism, clarity, clinical appropriateness.
                Respond with only: SCORE: [number between 0-100] REASONING: [brief explanation]"""
                
                response = ollama.generate(model='mistral', prompt=judge_prompt)
                result = response['response']
                
                # Parse score and reasoning
                if 'SCORE:' in result and 'REASONING:' in result:
                    score_part = result.split('REASONING:')[0].replace('SCORE:', '').strip()
                    reasoning_part = result.split('REASONING:')[1].strip()
                    
                    # Extract only the numeric part
                    score_match = re.search(r'\d+', score_part)
                    if score_match:
                        score = min(100, max(0, int(score_match.group())))  # Ensure 0-100 range
                    else:
                        score = 75
                        
                    return {'score': score, 'reasoning': reasoning_part}
                else:
                    return {'score': 75, 'reasoning': 'Email appears appropriate for medical professional.'}
            except:
                return {'score': 70, 'reasoning': 'Unable to evaluate automatically - appears professionally appropriate.'}
        except Exception as e:
            return {'score': 60, 'reasoning': 'Evaluation error occurred - basic template used.'}
    
    def process_incomplete_doctors_node(self, state: EmailGenerationState) -> EmailGenerationState:
        """Process doctors with incomplete data"""
        try:
            incomplete_count = len(state['incomplete_doctors'])
            progress_msg = f"✓ Processing {incomplete_count} incomplete doctors with template emails"
            print(progress_msg)
            state['progress_updates'].append(progress_msg)
            
            for i, doctor_id in enumerate(state['incomplete_doctors']):
                incomplete_msg = f"  📧 [{i+1}/{incomplete_count}] Creating template email for Dr. {doctor_id}"
                print(incomplete_msg)
                state['progress_updates'].append(incomplete_msg)
                
                dummy_email = f"""Subject: General Medical Updates

Dear Dr. {doctor_id},

We hope this message finds you well. We wanted to reach out with some general updates about our latest medical solutions that might be of interest to your practice.

Our team is committed to supporting healthcare professionals with evidence-based resources and clinical insights. We have several new developments in treatment protocols and patient care strategies that we believe could benefit your patients.

We would welcome the opportunity to connect and discuss how our resources might support your clinical practice. Please feel free to reach out if you would like more information or would be interested in a consultation.

Thank you for your dedication to patient care.

Best regards,
Medical Affairs Team
Clinical Solutions Division"""
                
                result = {
                    'doctor_id': doctor_id,
                    'doctor_name': f"Dr. {doctor_id}",
                    'specialty': 'Unknown - Incomplete Data',
                    'patients_count': 'N/A',
                    'publications': 'N/A',
                    'clinical_trials': 'N/A',
                    'priority_score': 0.0,
                    'top_topic': 'General',
                    'email_score': 60,
                    'reasoning': 'Template email used due to incomplete data',
                    'email': dummy_email,
                    'rag_content_used': 'N/A - Template used'
                }
                state['doctor_results'].append(result)
            
            incomplete_complete_msg = f"✅ Template emails generated for all {incomplete_count} incomplete doctors"
            print(incomplete_complete_msg)
            state['progress_updates'].append(incomplete_complete_msg)
            return state
        except Exception as e:
            error_msg = f"Incomplete doctors processing error: {str(e)}"
            state['errors'].append(error_msg)
            state['progress_updates'].append(f"❌ {error_msg}")
            return state
    
    def compile_results_node(self, state: EmailGenerationState) -> EmailGenerationState:
        """Compile final results with detailed email display for each doctor"""
        try:
            stats = state['regional_stats']
            results = []
            
            # Header Section
            results.append("=" * 100)
            results.append(f"🤖 AGENTIC EMAIL GENERATION RESULTS FOR {state['region'].upper()} REGION")
            results.append("=" * 100)
            results.append("")
            
            # Regional Statistics
            results.append("📊 REGIONAL OVERVIEW:")
            results.append(f"  🏥 Total Doctors: {stats['total_doctors']}")
            results.append(f"  🔬 Specialties: {stats['specialties']}")
            results.append(f"  👥 Average Patients per Doctor: {stats['avg_patients']:.1f}")
            results.append(f"  📧 Total Historical Emails: {stats['total_emails_sent']}")
            results.append(f"  📈 Average Open Rate: {stats['avg_open_rate']:.2%}")
            results.append("")
            
            # Process Complete Doctors
            complete_results = [r for r in state['doctor_results'] if r['priority_score'] > 0]
            incomplete_results = [r for r in state['doctor_results'] if r['priority_score'] == 0]
            
            if complete_results:
                results.append("🎯 COMPLETE DATA DOCTORS - PERSONALIZED EMAILS")
                results.append("=" * 80)
                results.append("")
                
                for i, result in enumerate(complete_results, 1):
                    results.append(f"👨‍⚕️ DOCTOR #{i}: {result['doctor_name']}")
                    results.append(f"   📋 Doctor ID: {result['doctor_id']}")
                    results.append(f"   🔬 Specialty: {result['specialty']}")
                    results.append(f"   👥 Patients (12 months): {result['patients_count']}")
                    results.append(f"   📚 Publications: {result['publications']}")
                    results.append(f"   🧪 Clinical Trials: {result['clinical_trials']}")
                    results.append(f"   ⭐ Priority Score: {result['priority_score']:.3f}")
                    results.append(f"   🎯 Top Interest Topic: {result['top_topic']}")
                    results.append(f"   🤖 Email Quality Score: {result['email_score']}/100")
                    results.append(f"   💭 AI Evaluation: {result['reasoning']}")
                    results.append(f"   📖 RAG Content Used: {result['rag_content_used']}")
                    results.append("")
                    results.append("📧 PERSONALIZED EMAIL:")
                    results.append("─" * 60)
                    results.append(result['email'])
                    results.append("─" * 60)
                    results.append("")
                    results.append("=" * 80)
                    results.append("")
            
            # Process Incomplete Doctors
            if incomplete_results:
                results.append("📝 INCOMPLETE DATA DOCTORS - TEMPLATE EMAILS")
                results.append("=" * 80)
                results.append("")
                
                for i, result in enumerate(incomplete_results, 1):
                    results.append(f"👨‍⚕️ DOCTOR #{i}: {result['doctor_name']}")
                    results.append(f"   📋 Doctor ID: {result['doctor_id']}")
                    results.append(f"   ⚠️  Data Status: {result['specialty']}")
                    results.append(f"   📊 Email Score: {result['email_score']}/100")
                    results.append(f"   💭 Note: {result['reasoning']}")
                    results.append("")
                    results.append("📧 TEMPLATE EMAIL:")
                    results.append("─" * 60)
                    results.append(result['email'])
                    results.append("─" * 60)
                    results.append("")
                    results.append("=" * 80)
                    results.append("")
            
            # Summary Section
            results.append("📈 PROCESSING SUMMARY")
            results.append("=" * 50)
            results.append(f"✅ Total Doctors Processed: {len(state['doctor_results'])}")
            results.append(f"🎯 Personalized Emails: {len(complete_results)}")
            results.append(f"📝 Template Emails: {len(incomplete_results)}")
            results.append(f"⭐ Average Email Quality: {sum(r['email_score'] for r in state['doctor_results']) / len(state['doctor_results']):.1f}/100")
            results.append("")
            
            # Error Section (if any)
            if state['errors']:
                results.append("⚠️  ERRORS ENCOUNTERED")
                results.append("=" * 30)
                for error in state['errors']:
                    results.append(f"❌ {error}")
                results.append("")
            
            results.append("🤖 Agentic Email Generation Workflow Completed Successfully! 🎉")
            results.append("=" * 100)
            
            state['final_output'] = "\n".join(results)
            final_msg = "✅ Comprehensive results compilation completed with all doctor emails displayed"
            print(final_msg)
            state['progress_updates'].append(final_msg)
            return state
            
        except Exception as e:
            error_msg = f"Results compilation error: {str(e)}"
            state['errors'].append(error_msg)
            state['progress_updates'].append(f"❌ {error_msg}")
            state['final_output'] = f"Error compiling results: {str(e)}"
            return state
    
    def run_agent_async(self, region: str) -> Generator[str, None, str]:
        """Run the agentic workflow with async updates"""
        initial_state = EmailGenerationState(
            region=region,
            raw_data=pd.DataFrame(),
            regional_stats={},
            complete_doctors=pd.DataFrame(),
            incomplete_doctors=[],
            doctor_results=[],
            current_doctor=None,
            current_priority_score=0.0,
            current_top_topic="",
            current_rag_content="",
            current_email="",
            current_judgment={},
            final_output="",
            errors=[],
            progress_updates=[]
        )
        
        # try:
        #     print(f"🚀 Starting agentic workflow for region: {region}")
        #     yield f"🚀 Starting agentic workflow for region: {region}\n"
            
        #     # Custom execution with progress updates
        #     current_state = initial_state
            
        #     # Execute each node and yield progress
        #     nodes_sequence = [
        #         ("validate_region", "🔍 Validating region..."),
        #         ("load_data", "📊 Loading regional
        try:
            print(f"🚀 Starting agentic workflow for region: {region}")
            yield f"🚀 Starting agentic workflow for region: {region}\n"
            
            # Custom execution with progress updates
            current_state = initial_state
            
            # Execute each node and yield progress
            nodes_sequence = [
                ("validate_region", "🔍 Validating region..."),
                ("load_data", "📊 Loading regional data..."),
                ("compute_stats", "📈 Computing statistics..."),
                ("check_completeness", "✅ Checking data completeness..."),
                ("process_doctors_batch", "👨‍⚕️ Processing doctors (this may take a while)..."),
                ("process_incomplete_doctors", "📝 Processing incomplete records..."),
                ("compile_results", "📋 Compiling final results...")
            ]
            
            for node_name, progress_msg in nodes_sequence:
                yield f"{progress_msg}\n"
                
                # Execute the node
                if node_name == "validate_region":
                    current_state = self.validate_region_node(current_state)
                elif node_name == "load_data":
                    current_state = self.load_data_node(current_state)
                elif node_name == "compute_stats":
                    current_state = self.compute_stats_node(current_state)
                elif node_name == "check_completeness":
                    current_state = self.check_completeness_node(current_state)
                elif node_name == "process_doctors_batch":
                    current_state = self.process_doctors_batch_node(current_state)
                elif node_name == "process_incomplete_doctors":
                    current_state = self.process_incomplete_doctors_node(current_state)
                elif node_name == "compile_results":
                    current_state = self.compile_results_node(current_state)
                
                # Yield any new progress updates from the node
                for update in current_state['progress_updates']:
                    if update:  # Only yield non-empty updates
                        yield f"{update}\n"
                
                # Clear progress updates to avoid duplication
                current_state['progress_updates'] = []
                
                # Check for errors and halt if critical error occurred
                if current_state['errors']:
                    error_summary = "\n".join([f"❌ {error}" for error in current_state['errors']])
                    yield f"\n⚠️ Errors encountered:\n{error_summary}\n"
                    if node_name in ["validate_region", "load_data"]:  # Critical errors
                        return "❌ Workflow stopped due to critical errors."
            
            # Final success message
            yield "🎉 Agentic workflow completed successfully!\n"
            yield "📊 Generating comprehensive results...\n"
            
            # Ensure we have the final output
            if not current_state['final_output']:
                current_state['final_output'] = "❌ No final output was generated during compilation step."
            
            return current_state['final_output']
            
        except Exception as e:
            error_msg = f"❌ Workflow execution error: {str(e)}"
            print(error_msg)
            yield f"{error_msg}\n"
            return f"Workflow failed with error: {str(e)}"

def create_gradio_interface():
    """Create the Gradio interface for the email generation agent"""
    
    # Initialize the agent
    agent = LangGraphEmailAgent()
    
    def run_workflow(region):
        """Wrapper function for Gradio that collects all progress updates"""
        if not region:
            return "Please select a region to begin the workflow."
        
        progress_log = []
        final_result = ""
        
        # Collect all progress updates and the final result
        generator = agent.run_agent_async(region)
        
        try:
            # Process all yielded values (progress updates)
            while True:
                try:
                    update = next(generator)
                    progress_log.append(update)
                except StopIteration as e:
                    # The return value is stored in e.value
                    final_result = e.value
                    break
        except Exception as e:
            return f"Error during execution: {str(e)}"
        
        # Combine progress log with final results
        progress_text = "".join(progress_log)
        
        if final_result:
            return f"{progress_text}\n{'='*50}\nFINAL RESULTS:\n{'='*50}\n\n{final_result}"
        else:
            return f"{progress_text}\n❌ No final results generated."
    
    # Available regions (you might want to load this dynamically)
    try:
        df = pd.read_csv('doctor_data_full.csv')
        regions = sorted(df['region'].unique().tolist())
    except:
        regions = ["North", "South", "East", "West", "Central"]  # Fallback
    
    # Create Gradio interface
    with gr.Blocks(title="🤖 Agentic Email Generation System", theme=gr.themes.Soft()) as demo:
        gr.Markdown("""
        # 🤖 Agentic Email Generation System
        
        This advanced system uses LangGraph to orchestrate an intelligent workflow that:
        - 📊 Analyzes regional doctor data
        - 🎯 Calculates personalized priority scores
        - 📚 Retrieves relevant medical content using RAG
        - ✍️ Generates customized emails using AI
        - 🤖 Evaluates email quality automatically
        - 📈 Provides comprehensive analytics
        
        **Select a region below to start the agentic workflow:**
        """)
        
        with gr.Row():
            with gr.Column(scale=1):
                region_dropdown = gr.Dropdown(
                    choices=regions,
                    label="🌍 Select Region",
                    # placeholder="Choose a region...",
                    value=None
                )
                
                run_button = gr.Button("🚀 Start Agentic Workflow", variant="primary", size="lg")
        
        with gr.Row():
            output_text = gr.Textbox(
                label="📊 Workflow Progress & Results",
                lines=30,
                max_lines=50,
                placeholder="Select a region and click 'Start Agentic Workflow' to begin...",
                show_copy_button=True
            )
        
        # Event handler
        run_button.click(
            fn=run_workflow,
            inputs=[region_dropdown],
            outputs=[output_text],
            show_progress=True
        )
        
        gr.Markdown("""
        ---
        ### 🔧 System Components:
        - **LangGraph**: Orchestrates the multi-step workflow
        - **RAG System**: Retrieves relevant medical content from PDF knowledge base  
        - **AI Email Generation**: Creates personalized emails using Ollama/Mistral
        - **Quality Assessment**: AI-powered email evaluation and scoring
        - **Analytics Engine**: Comprehensive reporting and insights
        
        ### 📋 Workflow Steps:
        1. **Region Validation** - Verify selected region exists in data
        2. **Data Loading** - Load and filter regional doctor records
        3. **Statistics Computation** - Calculate regional metrics and insights
        4. **Completeness Check** - Identify complete vs incomplete doctor profiles
        5. **Batch Processing** - Generate personalized emails for complete profiles
        6. **Template Processing** - Create template emails for incomplete profiles  
        7. **Results Compilation** - Aggregate all results with detailed analytics
        """)
    
    return demo

# Main execution
if __name__ == "__main__":
    print("🤖 Initializing Agentic Email Generation System...")
    
    # Create and launch the Gradio interface
    demo = create_gradio_interface()
    
    print("✅ System ready! Launching web interface...")
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=True,
        show_error=True,
        debug=True
    )