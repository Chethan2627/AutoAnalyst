import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os
import json
import plotly.express as px
import plotly.graph_objects as go
from groq import Groq
from dotenv import load_dotenv

# ── Optional speech recognition ───────────────────────────────
try:
    import speech_recognition as sr
    SR_AVAILABLE = True
except ImportError:
    SR_AVAILABLE = False

# ── Optional sklearn for ML ───────────────────────────────────
try:
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import LabelEncoder
    ML_AVAILABLE = True
except ImportError:
    ML_AVAILABLE = False

load_dotenv()
client = Groq(api_key=os.getenv('GROQ_API_KEY'))
MODEL  = 'llama-3.3-70b-versatile'

# ══════════════════════════════════════════════════════════════
# 16 INDIAN LANGUAGES
# ══════════════════════════════════════════════════════════════
LANGUAGES = {
    'English': {
        'code': 'en-IN',
        'welcome': 'Welcome', 'name_input': 'Enter your name to begin:',
        'upload': 'Upload your Factory Sensor CSV',
        'sample': '📋 Using sample factory data. Upload your own CSV above!',
        'kpi': '📊 Key Performance Indicators',
        'risk': '🚨 Machine Risk Alerts',
        'charts': '📈 Visual Analytics',
        'ai_section': '💬 Ask AI About Your Machines',
        'report_title': '📝 AI Maintenance Report',
        'report_btn': 'Generate Full Report 📋',
        'ask_btn': 'Ask AI 🤖', 'thinking': 'AI is thinking...',
        'generating': 'Generating report...',
        'history': '📜 Chat History',
        'voice_btn': '🎤 Speak Your Question',
        'listening': '🎤 Listening... Speak now!',
        'heard': 'Heard', 'no_speech': 'No speech detected. Try again!',
        'type_question': 'Or type your question here:',
        'chat_title': '💬 Chat with AI Bot',
        'chat_hello': '👋 Hello! Ask me anything about your machines!',
        'chat_placeholder': 'Type your question...',
        'chat_send': 'Send ➤', 'chat_clear': 'Clear 🗑️',
        'lang_label': '🌍 Select Language',
        'no_delay': '✅ All machines operating normally!',
        'sidebar_desc': 'AI-Powered Predictive Maintenance Platform',
        'suggestions': [
            'Which machines need immediate maintenance?',
            'What is causing high failure risk?',
            'Which machine type fails most?',
            'What maintenance actions do you recommend?'
        ],
        'report_prompt': 'Write a professional executive maintenance report in English.',
        'ml_training': '🤖 Training ML model on your data...',
        'ml_ready': '✅ Random Forest model trained!',
        'tab1': '🔮 Failure Probability', 'tab2': '🌡️ Temp vs Vibration',
        'tab3': '💚 Health Distribution', 'tab4': '⏱️ Runtime Analysis',
        'tab5': '🏭 Machine Type Risk',
    },
    'ಕನ್ನಡ': {
        'code': 'kn-IN',
        'welcome': 'ಸ್ವಾಗತ', 'name_input': 'ಪ್ರಾರಂಭಿಸಲು ನಿಮ್ಮ ಹೆಸರು ನಮೂದಿಸಿ:',
        'upload': 'ನಿಮ್ಮ ಫ್ಯಾಕ್ಟರಿ CSV ಅಪ್ಲೋಡ್ ಮಾಡಿ',
        'sample': '📋 ಮಾದರಿ ಡೇಟಾ ಬಳಸಲಾಗುತ್ತಿದೆ!',
        'kpi': '📊 ಪ್ರಮುಖ ಕಾರ್ಯಕ್ಷಮತೆ ಸೂಚಕಗಳು',
        'risk': '🚨 ಯಂತ್ರ ಅಪಾಯದ ಎಚ್ಚರಿಕೆಗಳು',
        'charts': '📈 ದೃಶ್ಯ ವಿಶ್ಲೇಷಣೆ',
        'ai_section': '💬 ನಿಮ್ಮ ಯಂತ್ರಗಳ ಬಗ್ಗೆ AI ಕೇಳಿ',
        'report_title': '📝 AI ನಿರ್ವಹಣಾ ವರದಿ',
        'report_btn': 'ಸಂಪೂರ್ಣ ವರದಿ ರಚಿಸಿ 📋',
        'ask_btn': 'AI ಕೇಳಿ 🤖', 'thinking': 'AI ಯೋಚಿಸುತ್ತಿದೆ...',
        'generating': 'ವರದಿ ರಚಿಸಲಾಗುತ್ತಿದೆ...',
        'history': '📜 ಚಾಟ್ ಇತಿಹಾಸ',
        'voice_btn': '🎤 ನಿಮ್ಮ ಪ್ರಶ್ನೆ ಮಾತನಾಡಿ',
        'listening': '🎤 ಆಲಿಸುತ್ತಿದೆ... ಈಗ ಮಾತನಾಡಿ!',
        'heard': 'ಕೇಳಿಸಿತು', 'no_speech': 'ಮಾತು ಕೇಳಿಸಲಿಲ್ಲ!',
        'type_question': 'ಅಥವಾ ಪ್ರಶ್ನೆ ಟೈಪ್ ಮಾಡಿ:',
        'chat_title': '💬 AI ಬಾಟ್ ಜೊತೆ ಮಾತನಾಡಿ',
        'chat_hello': '👋 ನಮಸ್ಕಾರ! ಯಾವುದೇ ಪ್ರಶ್ನೆ ಕೇಳಿ!',
        'chat_placeholder': 'ಪ್ರಶ್ನೆ ಟೈಪ್ ಮಾಡಿ...',
        'chat_send': 'ಕಳುಹಿಸಿ ➤', 'chat_clear': 'ತೆರವುಗೊಳಿಸಿ 🗑️',
        'lang_label': '🌍 ಭಾಷೆ ಆಯ್ಕೆ ಮಾಡಿ',
        'no_delay': '✅ ಎಲ್ಲಾ ಯಂತ್ರಗಳು ಸಾಮಾನ್ಯವಾಗಿ ಕಾರ್ಯನಿರ್ವಹಿಸುತ್ತಿವೆ!',
        'sidebar_desc': 'AI ಆಧಾರಿತ ಭವಿಷ್ಯಸೂಚಕ ನಿರ್ವಹಣಾ ವೇದಿಕೆ',
        'suggestions': [
            'ಯಾವ ಯಂತ್ರಗಳಿಗೆ ತಕ್ಷಣ ನಿರ್ವಹಣೆ ಬೇಕು?',
            'ಹೆಚ್ಚಿನ ವೈಫಲ್ಯ ಅಪಾಯಕ್ಕೆ ಕಾರಣವೇನು?',
            'ಯಾವ ಯಂತ್ರ ಪ್ರಕಾರ ಹೆಚ್ಚು ವಿಫಲವಾಗುತ್ತದೆ?',
            'ನೀವು ಯಾವ ನಿರ್ವಹಣಾ ಕ್ರಮಗಳನ್ನು ಶಿಫಾರಸು ಮಾಡುತ್ತೀರಿ?'
        ],
        'report_prompt': 'ಕನ್ನಡದಲ್ಲಿ ವೃತ್ತಿಪರ ನಿರ್ವಹಣಾ ವರದಿ ಬರೆಯಿರಿ.',
        'ml_training': '🤖 ML ಮಾದರಿ ತರಬೇತಿ ನೀಡಲಾಗುತ್ತಿದೆ...',
        'ml_ready': '✅ Random Forest ಮಾದರಿ ತಯಾರಾಗಿದೆ!',
        'tab1': '🔮 ವೈಫಲ್ಯ ಸಂಭಾವ್ಯತೆ', 'tab2': '🌡️ ತಾಪಮಾನ vs ಕಂಪನ',
        'tab3': '💚 ಆರೋಗ್ಯ ವಿತರಣೆ', 'tab4': '⏱️ ರನ್‌ಟೈಮ್ ವಿಶ್ಲೇಷಣೆ',
        'tab5': '🏭 ಯಂತ್ರ ಪ್ರಕಾರ ಅಪಾಯ',
    },
    'हिंदी': {
        'code': 'hi-IN',
        'welcome': 'स्वागत है', 'name_input': 'शुरू करने के लिए अपना नाम दर्ज करें:',
        'upload': 'अपनी फ़ैक्टरी CSV अपलोड करें',
        'sample': '📋 नमूना फ़ैक्टरी डेटा उपयोग हो रहा है!',
        'kpi': '📊 मुख्य प्रदर्शन संकेतक',
        'risk': '🚨 मशीन जोखिम अलर्ट',
        'charts': '📈 दृश्य विश्लेषण',
        'ai_section': '💬 AI से अपनी मशीनों के बारे में पूछें',
        'report_title': '📝 AI रखरखाव रिपोर्ट',
        'report_btn': 'पूरी रिपोर्ट बनाएं 📋',
        'ask_btn': 'AI से पूछें 🤖', 'thinking': 'AI सोच रहा है...',
        'generating': 'रिपोर्ट बनाई जा रही है...',
        'history': '📜 चैट इतिहास',
        'voice_btn': '🎤 अपना प्रश्न बोलें',
        'listening': '🎤 सुन रहा है... अभी बोलें!',
        'heard': 'सुना', 'no_speech': 'कोई आवाज नहीं मिली!',
        'type_question': 'या अपना प्रश्न टाइप करें:',
        'chat_title': '💬 AI बॉट से बात करें',
        'chat_hello': '👋 नमस्ते! कुछ भी पूछें!',
        'chat_placeholder': 'प्रश्न टाइप करें...',
        'chat_send': 'भेजें ➤', 'chat_clear': 'साफ करें 🗑️',
        'lang_label': '🌍 भाषा चुनें',
        'no_delay': '✅ सभी मशीनें सामान्य रूप से काम कर रही हैं!',
        'sidebar_desc': 'AI-संचालित पूर्वानुमान रखरखाव प्लेटफ़ॉर्म',
        'suggestions': [
            'किन मशीनों को तुरंत रखरखाव चाहिए?',
            'उच्च विफलता जोखिम का कारण क्या है?',
            'कौन सा मशीन प्रकार सबसे ज्यादा विफल होता है?',
            'आप क्या रखरखाव सुझाते हैं?'
        ],
        'report_prompt': 'हिंदी में पेशेवर रखरखाव रिपोर्ट लिखें।',
        'ml_training': '🤖 ML मॉडल प्रशिक्षित हो रहा है...',
        'ml_ready': '✅ Random Forest मॉडल तैयार!',
        'tab1': '🔮 विफलता संभावना', 'tab2': '🌡️ तापमान vs कंपन',
        'tab3': '💚 स्वास्थ्य वितरण', 'tab4': '⏱️ रनटाइम विश्लेषण',
        'tab5': '🏭 मशीन प्रकार जोखिम',
    },
    'தமிழ்': {
        'code': 'ta-IN',
        'welcome': 'வரவேற்கிறோம்', 'name_input': 'தொடங்க உங்கள் பெயரை உள்ளிடுக:',
        'upload': 'உங்கள் தொழிற்சாலை CSV பதிவேற்றுக',
        'sample': '📋 மாதிரி தொழிற்சாலை தரவு பயன்படுத்தப்படுகிறது!',
        'kpi': '📊 முக்கிய செயல்திறன் குறிகாட்டிகள்',
        'risk': '🚨 இயந்திர ஆபத்து எச்சரிக்கைகள்',
        'charts': '📈 காட்சி பகுப்பாய்வு',
        'ai_section': '💬 உங்கள் இயந்திரங்களைப் பற்றி AI ஐ கேளுங்கள்',
        'report_title': '📝 AI பராமரிப்பு அறிக்கை',
        'report_btn': 'முழு அறிக்கை உருவாக்கு 📋',
        'ask_btn': 'AI ஐ கேளுங்கள் 🤖', 'thinking': 'AI யோசிக்கிறது...',
        'generating': 'அறிக்கை உருவாக்கப்படுகிறது...',
        'history': '📜 அரட்டை வரலாறு',
        'voice_btn': '🎤 உங்கள் கேள்வியை பேசுங்கள்',
        'listening': '🎤 கேட்கிறது... இப்போது பேசுங்கள்!',
        'heard': 'கேட்டது', 'no_speech': 'பேச்சு கண்டறியப்படவில்லை!',
        'type_question': 'அல்லது உங்கள் கேள்வியை தட்டச்சு செய்யுங்கள்:',
        'chat_title': '💬 AI போட் உடன் பேசுங்கள்',
        'chat_hello': '👋 வணக்கம்! எதையும் கேளுங்கள்!',
        'chat_placeholder': 'கேள்வியை தட்டச்சு செய்யுங்கள்...',
        'chat_send': 'அனுப்பு ➤', 'chat_clear': 'அழி 🗑️',
        'lang_label': '🌍 மொழியை தேர்ந்தெடுங்கள்',
        'no_delay': '✅ அனைத்து இயந்திரங்களும் சாதாரணமாக இயங்குகின்றன!',
        'sidebar_desc': 'AI-இயக்கப்படும் முன்கூட்டிய பராமரிப்பு தளம்',
        'suggestions': [
            'எந்த இயந்திரங்களுக்கு உடனடி பராமரிப்பு தேவை?',
            'அதிக தோல்வி ஆபத்துக்கு என்ன காரணம்?',
            'எந்த இயந்திர வகை அதிகம் தோல்வியடைகிறது?',
            'என்ன பராமரிப்பு நடவடிக்கைகளை பரிந்துரைக்கிறீர்கள்?'
        ],
        'report_prompt': 'தமிழில் தொழில்முறை பராமரிப்பு அறிக்கை எழுதுங்கள்.',
        'ml_training': '🤖 ML மாதிரி பயிற்சி அளிக்கப்படுகிறது...',
        'ml_ready': '✅ Random Forest மாதிரி தயார்!',
        'tab1': '🔮 தோல்வி நிகழ்தகவு', 'tab2': '🌡️ வெப்பம் vs அதிர்வு',
        'tab3': '💚 சுகாதார விநியோகம்', 'tab4': '⏱️ இயக்க நேர பகுப்பாய்வு',
        'tab5': '🏭 இயந்திர வகை ஆபத்து',
    },
    'తెలుగు': {
        'code': 'te-IN',
        'welcome': 'స్వాగతం', 'name_input': 'ప్రారంభించడానికి మీ పేరు నమోదు చేయండి:',
        'upload': 'మీ ఫ్యాక్టరీ CSV అప్లోడ్ చేయండి',
        'sample': '📋 నమూనా ఫ్యాక్టరీ డేటా ఉపయోగించబడుతోంది!',
        'kpi': '📊 కీలక పనితీరు సూచికలు',
        'risk': '🚨 మెషిన్ రిస్క్ హెచ్చరికలు',
        'charts': '📈 దృశ్య విశ్లేషణ',
        'ai_section': '💬 మీ మెషీన్ల గురించి AI ని అడగండి',
        'report_title': '📝 AI నిర్వహణ నివేదిక',
        'report_btn': 'పూర్తి నివేదిక రూపొందించు 📋',
        'ask_btn': 'AI అడగండి 🤖', 'thinking': 'AI ఆలోచిస్తోంది...',
        'generating': 'నివేదిక రూపొందించబడుతోంది...',
        'history': '📜 చాట్ చరిత్ర',
        'voice_btn': '🎤 మీ ప్రశ్న మాట్లాడండి',
        'listening': '🎤 వింటున్నాను... ఇప్పుడు మాట్లాడండి!',
        'heard': 'విన్నాను', 'no_speech': 'మాట వినబడలేదు!',
        'type_question': 'లేదా మీ ప్రశ్న టైప్ చేయండి:',
        'chat_title': '💬 AI బాట్ తో మాట్లాడండి',
        'chat_hello': '👋 నమస్కారం! ఏదైనా అడగండి!',
        'chat_placeholder': 'ప్రశ్న టైప్ చేయండి...',
        'chat_send': 'పంపండి ➤', 'chat_clear': 'తొలగించు 🗑️',
        'lang_label': '🌍 భాష ఎంచుకోండి',
        'no_delay': '✅ అన్ని మెషీన్లు సాధారణంగా పని చేస్తున్నాయి!',
        'sidebar_desc': 'AI-ఆధారిత అంచనా నిర్వహణ వేదిక',
        'suggestions': [
            'ఏ మెషీన్లకు తక్షణ నిర్వహణ అవసరం?',
            'అధిక వైఫల్య ప్రమాదానికి కారణం ఏమిటి?',
            'ఏ మెషీన్ రకం అత్యధికంగా విఫలమవుతుంది?',
            'మీరు ఏ నిర్వహణ చర్యలు సిఫారసు చేస్తున్నారు?'
        ],
        'report_prompt': 'తెలుగులో వృత్తిపరమైన నిర్వహణ నివేదిక రాయండి.',
        'ml_training': '🤖 ML మోడల్ శిక్షణ పొందుతోంది...',
        'ml_ready': '✅ Random Forest మోడల్ సిద్ధం!',
        'tab1': '🔮 వైఫల్య సంభావ్యత', 'tab2': '🌡️ ఉష్ణోగ్రత vs కంపనం',
        'tab3': '💚 ఆరోగ్య పంపిణీ', 'tab4': '⏱️ రన్‌టైమ్ విశ్లేషణ',
        'tab5': '🏭 మెషీన్ రకం ప్రమాదం',
    },
    'മലയാളം': {
        'code': 'ml-IN',
        'welcome': 'സ്വാഗതം', 'name_input': 'ആരംഭിക്കാൻ നിങ്ങളുടെ പേര് നൽകുക:',
        'upload': 'നിങ്ങളുടെ ഫാക്ടറി CSV അപ്‌ലോഡ് ചെയ്യുക',
        'sample': '📋 സാമ്പിൾ ഫാക്ടറി ഡാറ്റ ഉപയോഗിക്കുന്നു!',
        'kpi': '📊 പ്രധാന പ്രകടന സൂചകങ്ങൾ',
        'risk': '🚨 മെഷീൻ അപകട മുന്നറിയിപ്പുകൾ',
        'charts': '📈 ദൃശ്യ വിശകലനം',
        'ai_section': '💬 നിങ്ങളുടെ മെഷീനുകളെ കുറിച്ച് AI യോട് ചോദിക്കുക',
        'report_title': '📝 AI അറ്റകുറ്റ റിപ്പോർട്ട്',
        'report_btn': 'പൂർണ്ണ റിപ്പോർട്ട് ഉണ്ടാക്കുക 📋',
        'ask_btn': 'AI യോട് ചോദിക്കുക 🤖', 'thinking': 'AI ചിന്തിക്കുന്നു...',
        'generating': 'റിപ്പോർട്ട് ഉണ്ടാക്കുന്നു...',
        'history': '📜 ചാറ്റ് ചരിത്രം',
        'voice_btn': '🎤 നിങ്ങളുടെ ചോദ്യം പറയുക',
        'listening': '🎤 ശ്രദ്ധിക്കുന്നു... ഇപ്പോൾ പറയുക!',
        'heard': 'കേട്ടു', 'no_speech': 'ശബ്ദം കണ്ടെത്തിയില്ല!',
        'type_question': 'അല്ലെങ്കിൽ നിങ്ങളുടെ ചോദ്യം ടൈപ്പ് ചെയ്യുക:',
        'chat_title': '💬 AI ബോട്ടുമായി സംസാരിക്കുക',
        'chat_hello': '👋 നമസ്കാരം! എന്തും ചോദിക്കൂ!',
        'chat_placeholder': 'ചോദ്യം ടൈപ്പ് ചെയ്യുക...',
        'chat_send': 'അയക്കുക ➤', 'chat_clear': 'മായ്ക്കുക 🗑️',
        'lang_label': '🌍 ഭാഷ തിരഞ്ഞെടുക്കുക',
        'no_delay': '✅ എല്ലാ മെഷീനുകളും സാധാരണ പ്രവർത്തിക്കുന്നു!',
        'sidebar_desc': 'AI-ശക്തിയുള്ള പ്രവചന അറ്റകുറ്റ പ്ലാറ്റ്ഫോം',
        'suggestions': [
            'ഏത് മെഷീനുകൾക്ക് ഉടനടി അറ്റകുറ്റം ആവശ്യമാണ്?',
            'ഉയർന്ന പരാജയ അപകടത്തിന് കാരണം എന്താണ്?',
            'ഏത് മെഷീൻ തരം ഏറ്റവും കൂടുതൽ പരാജയപ്പെടുന്നു?',
            'ഏത് അറ്റകുറ്റ നടപടികൾ ശുപാർശ ചെയ്യുന്നു?'
        ],
        'report_prompt': 'മലയാളത്തിൽ പ്രൊഫഷണൽ അറ്റകുറ്റ റിപ്പോർട്ട് എഴുതുക.',
        'ml_training': '🤖 ML മോഡൽ പരിശീലിപ്പിക്കുന്നു...',
        'ml_ready': '✅ Random Forest മോഡൽ തയ്യാർ!',
        'tab1': '🔮 പരാജയ സാധ്യത', 'tab2': '🌡️ ഊഷ്മാവ് vs കമ്പനം',
        'tab3': '💚 ആരോഗ്യ വിതരണം', 'tab4': '⏱️ റൺടൈം വിശകലനം',
        'tab5': '🏭 മെഷീൻ തരം അപകടം',
    },
    'বাংলা': {
        'code': 'bn-IN',
        'welcome': 'স্বাগতম', 'name_input': 'শুরু করতে আপনার নাম লিখুন:',
        'upload': 'আপনার ফ্যাক্টরি CSV আপলোড করুন',
        'sample': '📋 নমুনা ফ্যাক্টরি ডেটা ব্যবহার হচ্ছে!',
        'kpi': '📊 মূল কর্মক্ষমতা সূচক',
        'risk': '🚨 মেশিন ঝুঁকি সতর্কতা',
        'charts': '📈 দৃশ্য বিশ্লেষণ',
        'ai_section': '💬 আপনার মেশিন সম্পর্কে AI কে জিজ্ঞাসা করুন',
        'report_title': '📝 AI রক্ষণাবেক্ষণ প্রতিবেদন',
        'report_btn': 'সম্পূর্ণ প্রতিবেদন তৈরি করুন 📋',
        'ask_btn': 'AI কে জিজ্ঞাসা করুন 🤖', 'thinking': 'AI ভাবছে...',
        'generating': 'প্রতিবেদন তৈরি হচ্ছে...',
        'history': '📜 চ্যাট ইতিহাস',
        'voice_btn': '🎤 আপনার প্রশ্ন বলুন',
        'listening': '🎤 শুনছি... এখন বলুন!',
        'heard': 'শুনলাম', 'no_speech': 'কোন কথা শোনা যায়নি!',
        'type_question': 'অথবা আপনার প্রশ্ন টাইপ করুন:',
        'chat_title': '💬 AI বটের সাথে কথা বলুন',
        'chat_hello': '👋 নমস্কার! যেকোনো প্রশ্ন করুন!',
        'chat_placeholder': 'প্রশ্ন টাইপ করুন...',
        'chat_send': 'পাঠান ➤', 'chat_clear': 'মুছুন 🗑️',
        'lang_label': '🌍 ভাষা নির্বাচন করুন',
        'no_delay': '✅ সব মেশিন স্বাভাবিকভাবে কাজ করছে!',
        'sidebar_desc': 'AI-চালিত ভবিষ্যদ্বাণীমূলক রক্ষণাবেক্ষণ প্ল্যাটফর্ম',
        'suggestions': [
            'কোন মেশিনগুলোর তাৎক্ষণিক রক্ষণাবেক্ষণ দরকার?',
            'উচ্চ ব্যর্থতার ঝুঁকির কারণ কী?',
            'কোন মেশিনের ধরন সবচেয়ে বেশি ব্যর্থ হয়?',
            'আপনি কী রক্ষণাবেক্ষণ পদক্ষেপ সুপারিশ করেন?'
        ],
        'report_prompt': 'বাংলায় পেশাদার রক্ষণাবেক্ষণ প্রতিবেদন লিখুন।',
        'ml_training': '🤖 ML মডেল প্রশিক্ষিত হচ্ছে...',
        'ml_ready': '✅ Random Forest মডেল প্রস্তুত!',
        'tab1': '🔮 ব্যর্থতার সম্ভাবনা', 'tab2': '🌡️ তাপমাত্রা vs কম্পন',
        'tab3': '💚 স্বাস্থ্য বিতরণ', 'tab4': '⏱️ রানটাইম বিশ্লেষণ',
        'tab5': '🏭 মেশিন টাইপ ঝুঁকি',
    },
    'ਪੰਜਾਬੀ': {
        'code': 'pa-IN',
        'welcome': 'ਜੀ ਆਇਆਂ ਨੂੰ', 'name_input': 'ਸ਼ੁਰੂ ਕਰਨ ਲਈ ਆਪਣਾ ਨਾਮ ਦਰਜ ਕਰੋ:',
        'upload': 'ਆਪਣੀ ਫੈਕਟਰੀ CSV ਅਪਲੋਡ ਕਰੋ',
        'sample': '📋 ਨਮੂਨਾ ਫੈਕਟਰੀ ਡੇਟਾ ਵਰਤਿਆ ਜਾ ਰਿਹਾ ਹੈ!',
        'kpi': '📊 ਮੁੱਖ ਪ੍ਰਦਰਸ਼ਨ ਸੂਚਕ',
        'risk': '🚨 ਮਸ਼ੀਨ ਜੋਖਮ ਚੇਤਾਵਨੀਆਂ',
        'charts': '📈 ਵਿਜ਼ੂਅਲ ਵਿਸ਼ਲੇਸ਼ਣ',
        'ai_section': '💬 ਆਪਣੀਆਂ ਮਸ਼ੀਨਾਂ ਬਾਰੇ AI ਤੋਂ ਪੁੱਛੋ',
        'report_title': '📝 AI ਰੱਖ-ਰਖਾਅ ਰਿਪੋਰਟ',
        'report_btn': 'ਪੂਰੀ ਰਿਪੋਰਟ ਬਣਾਓ 📋',
        'ask_btn': 'AI ਤੋਂ ਪੁੱਛੋ 🤖', 'thinking': 'AI ਸੋਚ ਰਿਹਾ ਹੈ...',
        'generating': 'ਰਿਪੋਰਟ ਬਣਾਈ ਜਾ ਰਹੀ ਹੈ...',
        'history': '📜 ਚੈਟ ਇਤਿਹਾਸ',
        'voice_btn': '🎤 ਆਪਣਾ ਸਵਾਲ ਬੋਲੋ',
        'listening': '🎤 ਸੁਣ ਰਿਹਾ ਹਾਂ... ਹੁਣ ਬੋਲੋ!',
        'heard': 'ਸੁਣਿਆ', 'no_speech': 'ਕੋਈ ਆਵਾਜ਼ ਨਹੀਂ ਮਿਲੀ!',
        'type_question': 'ਜਾਂ ਆਪਣਾ ਸਵਾਲ ਟਾਈਪ ਕਰੋ:',
        'chat_title': '💬 AI ਬੋਟ ਨਾਲ ਗੱਲ ਕਰੋ',
        'chat_hello': '👋 ਸਤ ਸ੍ਰੀ ਅਕਾਲ! ਕੁਝ ਵੀ ਪੁੱਛੋ!',
        'chat_placeholder': 'ਸਵਾਲ ਟਾਈਪ ਕਰੋ...',
        'chat_send': 'ਭੇਜੋ ➤', 'chat_clear': 'ਸਾਫ਼ ਕਰੋ 🗑️',
        'lang_label': '🌍 ਭਾਸ਼ਾ ਚੁਣੋ',
        'no_delay': '✅ ਸਾਰੀਆਂ ਮਸ਼ੀਨਾਂ ਆਮ ਤੌਰ ਤੇ ਕੰਮ ਕਰ ਰਹੀਆਂ ਹਨ!',
        'sidebar_desc': 'AI-ਸੰਚਾਲਿਤ ਭਵਿੱਖਬਾਣੀ ਰੱਖ-ਰਖਾਅ ਪਲੇਟਫਾਰਮ',
        'suggestions': [
            'ਕਿਹੜੀਆਂ ਮਸ਼ੀਨਾਂ ਨੂੰ ਤੁਰੰਤ ਰੱਖ-ਰਖਾਅ ਚਾਹੀਦਾ ਹੈ?',
            'ਉੱਚ ਅਸਫਲਤਾ ਜੋਖਮ ਦਾ ਕਾਰਨ ਕੀ ਹੈ?',
            'ਕਿਹੜਾ ਮਸ਼ੀਨ ਕਿਸਮ ਸਭ ਤੋਂ ਵੱਧ ਅਸਫਲ ਹੁੰਦਾ ਹੈ?',
            'ਤੁਸੀਂ ਕਿਹੜੇ ਰੱਖ-ਰਖਾਅ ਉਪਾਅ ਸੁਝਾਉਂਦੇ ਹੋ?'
        ],
        'report_prompt': 'ਪੰਜਾਬੀ ਵਿੱਚ ਪੇਸ਼ੇਵਰ ਰੱਖ-ਰਖਾਅ ਰਿਪੋਰਟ ਲਿਖੋ।',
        'ml_training': '🤖 ML ਮਾਡਲ ਸਿਖਲਾਈ ਦਿੱਤੀ ਜਾ ਰਹੀ ਹੈ...',
        'ml_ready': '✅ Random Forest ਮਾਡਲ ਤਿਆਰ!',
        'tab1': '🔮 ਅਸਫਲਤਾ ਸੰਭਾਵਨਾ', 'tab2': '🌡️ ਤਾਪਮਾਨ vs ਕੰਬਣੀ',
        'tab3': '💚 ਸਿਹਤ ਵੰਡ', 'tab4': '⏱️ ਰਨਟਾਈਮ ਵਿਸ਼ਲੇਸ਼ਣ',
        'tab5': '🏭 ਮਸ਼ੀਨ ਕਿਸਮ ਜੋਖਮ',
    },
    'ગુજરાતી': {
        'code': 'gu-IN',
        'welcome': 'સ્વાગત છે', 'name_input': 'શરૂ કરવા માટે તમારું નામ દાખલ કરો:',
        'upload': 'તમારી ફેક્ટરી CSV અપલોડ કરો',
        'sample': '📋 નમૂના ફેક્ટરી ડેટા વપરાઈ રહ્યો છે!',
        'kpi': '📊 મુખ્ય પ્રદર્શન સૂચકાંકો',
        'risk': '🚨 મશીન જોખમ ચેતવણીઓ',
        'charts': '📈 દ્રશ્ય વિશ્લેષણ',
        'ai_section': '💬 તમારી મશીનો વિશે AI ને પૂછો',
        'report_title': '📝 AI જાળવણી અહેવાલ',
        'report_btn': 'સંપૂર્ણ અહેવાલ બનાવો 📋',
        'ask_btn': 'AI ને પૂછો 🤖', 'thinking': 'AI વિચારી રહ્યો છે...',
        'generating': 'અહેવાલ બનાવાઈ રહ્યો છે...',
        'history': '📜 ચેટ ઇતિહાસ',
        'voice_btn': '🎤 તમારો પ્રશ્ન બોલો',
        'listening': '🎤 સાંભળી રહ્યો છું... હવે બોલો!',
        'heard': 'સાંભળ્યું', 'no_speech': 'કોઈ અવાજ મળ્યો નથી!',
        'type_question': 'અથવા તમારો પ્રશ્ન ટાઇપ કરો:',
        'chat_title': '💬 AI બૉટ સાથે વાત કરો',
        'chat_hello': '👋 નમસ્તે! કંઈ પણ પૂછો!',
        'chat_placeholder': 'પ્રશ્ન ટાઇપ કરો...',
        'chat_send': 'મોકલો ➤', 'chat_clear': 'સાફ કરો 🗑️',
        'lang_label': '🌍 ભાષા પસંદ કરો',
        'no_delay': '✅ બધી મશીનો સામાન્ય રીતે કાર્ય કરી રહી છે!',
        'sidebar_desc': 'AI-સંચાલિત ભવિષ્યવાણી જાળવણી પ્લેટફોર્મ',
        'suggestions': [
            'કઈ મશીનોને તાત્કાલિક જાળવણીની જરૂર છે?',
            'ઉચ્ચ નિષ્ફળતા જોખમ માટે શું કારણ છે?',
            'કયો મશીન પ્રકાર સૌથી વધુ નિષ્ફળ થાય છે?',
            'તમે કઈ જાળવણી ક્રિયાઓ ભલામણ કરો છો?'
        ],
        'report_prompt': 'ગુજરાતીમાં વ્યાવસાયિક જાળવણી અહેવાલ લખો.',
        'ml_training': '🤖 ML મોડેલ તાલીમ આપવામાં આવી રહ્યું છે...',
        'ml_ready': '✅ Random Forest મોડેલ તૈયાર!',
        'tab1': '🔮 નિષ્ફળતા સંભાવ્યતા', 'tab2': '🌡️ તાપમાન vs કંપન',
        'tab3': '💚 આરોગ્ય વિતરણ', 'tab4': '⏱️ રનટાઇમ વિશ્લેષણ',
        'tab5': '🏭 મશીન પ્રકાર જોખમ',
    },
    'मराठी': {
        'code': 'mr-IN',
        'welcome': 'स्वागत आहे', 'name_input': 'सुरू करण्यासाठी तुमचे नाव प्रविष्ट करा:',
        'upload': 'तुमची फॅक्टरी CSV अपलोड करा',
        'sample': '📋 नमुना फॅक्टरी डेटा वापरला जात आहे!',
        'kpi': '📊 मुख्य कामगिरी निर्देशक',
        'risk': '🚨 मशीन जोखीम इशारे',
        'charts': '📈 दृश्य विश्लेषण',
        'ai_section': '💬 तुमच्या मशीनांबद्दल AI ला विचारा',
        'report_title': '📝 AI देखभाल अहवाल',
        'report_btn': 'पूर्ण अहवाल तयार करा 📋',
        'ask_btn': 'AI ला विचारा 🤖', 'thinking': 'AI विचार करत आहे...',
        'generating': 'अहवाल तयार होत आहे...',
        'history': '📜 चॅट इतिहास',
        'voice_btn': '🎤 तुमचा प्रश्न बोला',
        'listening': '🎤 ऐकत आहे... आता बोला!',
        'heard': 'ऐकले', 'no_speech': 'आवाज आढळला नाही!',
        'type_question': 'किंवा तुमचा प्रश्न टाइप करा:',
        'chat_title': '💬 AI बॉटशी बोला',
        'chat_hello': '👋 नमस्कार! काहीही विचारा!',
        'chat_placeholder': 'प्रश्न टाइप करा...',
        'chat_send': 'पाठवा ➤', 'chat_clear': 'साफ करा 🗑️',
        'lang_label': '🌍 भाषा निवडा',
        'no_delay': '✅ सर्व मशीन सामान्यपणे कार्यरत आहेत!',
        'sidebar_desc': 'AI-चालित भविष्यसूचक देखभाल व्यासपीठ',
        'suggestions': [
            'कोणत्या मशीनांना तातडीने देखभाल हवी?',
            'उच्च अपयश जोखमीचे कारण काय?',
            'कोणता मशीन प्रकार सर्वाधिक अपयशी होतो?',
            'कोणत्या देखभाल उपाय सुचवता?'
        ],
        'report_prompt': 'मराठीत व्यावसायिक देखभाल अहवाल लिहा.',
        'ml_training': '🤖 ML मॉडेल प्रशिक्षण देत आहे...',
        'ml_ready': '✅ Random Forest मॉडेल तयार!',
        'tab1': '🔮 अपयश संभाव्यता', 'tab2': '🌡️ तापमान vs कंपन',
        'tab3': '💚 आरोग्य वितरण', 'tab4': '⏱️ रनटाइम विश्लेषण',
        'tab5': '🏭 मशीन प्रकार जोखीम',
    },
    'ଓଡ଼ିଆ': {
        'code': 'or-IN', 'welcome': 'ସ୍ୱାଗତ', 'name_input': 'ଆରମ୍ଭ କରିବାକୁ ଆପଣଙ୍କ ନାମ ଦିଅନ୍ତୁ:',
        'upload': 'ଆପଣଙ୍କ ଫ୍ୟାକ୍ଟରି CSV ଅପଲୋଡ୍ କରନ୍ତୁ',
        'sample': '📋 ନମୁନା ଫ୍ୟାକ୍ଟରି ଡାଟା ବ୍ୟବହୃତ ହଉଛି!',
        'kpi': '📊 ମୁଖ୍ୟ କାର୍ଯ୍ୟଦକ୍ଷତା ସୂଚକ', 'risk': '🚨 ମେସିନ ବିପଦ ସତର୍କତା',
        'charts': '📈 ଦୃଶ୍ୟ ବିଶ୍ଲେଷଣ', 'ai_section': '💬 AI କୁ ପଚାରନ୍ତୁ',
        'report_title': '📝 AI ରଖଣା ରିପୋର୍ଟ', 'report_btn': 'ସଂପୂର୍ଣ ରିପୋର୍ଟ ତିଆରି ✅',
        'ask_btn': 'AI ପଚାର 🤖', 'thinking': 'AI ଭାବୁଛି...',
        'generating': 'ରିପୋର୍ଟ ତିଆରି ହଉଛି...', 'history': '📜 ଚ୍ୟାଟ୍ ଇତିହାସ',
        'voice_btn': '🎤 ପ୍ରଶ୍ନ କୁହନ୍ତୁ', 'listening': '🎤 ଶୁଣୁଛି...',
        'heard': 'ଶୁଣିଲି', 'no_speech': 'ଶବ୍ଦ ମିଳିଲା ନାହିଁ!',
        'type_question': 'ପ୍ରଶ୍ନ ଟାଇପ୍ କରନ୍ତୁ:', 'chat_title': '💬 AI ବଟ',
        'chat_hello': '👋 ନମସ୍କାର!', 'chat_placeholder': 'ପ୍ରଶ୍ନ ଟାଇପ୍...',
        'chat_send': 'ପଠାନ୍ତୁ ➤', 'chat_clear': 'ସଫା 🗑️', 'lang_label': '🌍 ଭାଷା',
        'no_delay': '✅ ସବୁ ମେସିନ ସ୍ୱାଭାବିକ!', 'sidebar_desc': 'AI ରଖଣା ପ୍ଲାଟଫର୍ମ',
        'suggestions': ['କେଉଁ ମେସିନ ଅଧିକ ବିପଦ?', 'ମୋଟ ସ୍ୱାସ୍ଥ୍ୟ?', 'ସର୍ବୋଚ୍ଚ ତାପ?', 'ସୁପାରିଶ?'],
        'report_prompt': 'ଓଡ଼ିଆରେ ରଖଣା ରିପୋର୍ଟ ଲିଖନ୍ତୁ।',
        'ml_training': '🤖 ML ତାଲିମ...', 'ml_ready': '✅ ମଡେଲ ପ୍ରସ୍ତୁତ!',
        'tab1': '🔮 ବିଫଳତା', 'tab2': '🌡️ ତାପ vs କମ୍ପନ',
        'tab3': '💚 ସ୍ୱାସ୍ଥ୍ୟ', 'tab4': '⏱️ ରନଟାଇମ', 'tab5': '🏭 ମେସିନ ବିପଦ',
    },
    'অসমীয়া': {
        'code': 'as-IN', 'welcome': 'স্বাগতম', 'name_input': 'আৰম্ভ কৰিবলৈ আপোনাৰ নাম দিয়ক:',
        'upload': 'আপোনাৰ কাৰখানা CSV আপলোড কৰক',
        'sample': '📋 নমুনা কাৰখানা ডেটা ব্যৱহাৰ হৈছে!',
        'kpi': '📊 মুখ্য কাৰ্যক্ষমতা সূচক', 'risk': '🚨 মেচিন বিপদ সতৰ্কবাৰ্তা',
        'charts': '📈 দৃশ্য বিশ্লেষণ', 'ai_section': '💬 AI ক সোধক',
        'report_title': '📝 AI ৰক্ষণাবেক্ষণ প্ৰতিবেদন', 'report_btn': 'সম্পূৰ্ণ প্ৰতিবেদন 📋',
        'ask_btn': 'AI সোধক 🤖', 'thinking': 'AI ভাবিছে...',
        'generating': 'প্ৰতিবেদন তৈয়াৰ...', 'history': '📜 চেট ইতিহাস',
        'voice_btn': '🎤 প্ৰশ্ন কওক', 'listening': '🎤 শুনিছো...',
        'heard': 'শুনিলো', 'no_speech': 'শব্দ পোৱা নগল!',
        'type_question': 'প্ৰশ্ন টাইপ কৰক:', 'chat_title': '💬 AI বট',
        'chat_hello': '👋 নমস্কাৰ!', 'chat_placeholder': 'প্ৰশ্ন টাইপ...',
        'chat_send': 'পঠাওক ➤', 'chat_clear': 'পৰিষ্কাৰ 🗑️', 'lang_label': '🌍 ভাষা',
        'no_delay': '✅ সকলো মেচিন স্বাভাৱিক!', 'sidebar_desc': 'AI ৰক্ষণাবেক্ষণ প্লেটফৰ্ম',
        'suggestions': ['কোন মেচিনত অধিক বিপদ?', 'গড় স্বাস্থ্য?', 'সৰ্বোচ্চ তাপ?', 'পৰামৰ্শ?'],
        'report_prompt': 'অসমীয়াত ৰক্ষণাবেক্ষণ প্ৰতিবেদন লিখক।',
        'ml_training': '🤖 ML প্ৰশিক্ষণ...', 'ml_ready': '✅ মডেল সাজু!',
        'tab1': '🔮 বিফলতা', 'tab2': '🌡️ তাপ vs কম্পন',
        'tab3': '💚 স্বাস্থ্য', 'tab4': '⏱️ ৰানটাইম', 'tab5': '🏭 মেচিন বিপদ',
    },
    'संस्कृतम्': {
        'code': 'sa-IN', 'welcome': 'स्वागतम्', 'name_input': 'स्वनाम लिखतु:',
        'upload': 'CSV संस्थापयतु', 'sample': '📋 आदर्श सामग्री!',
        'kpi': '📊 प्रदर्शन सूचकाः', 'risk': '🚨 यन्त्र जोखिम',
        'charts': '📈 विश्लेषणम्', 'ai_section': '💬 AI पृच्छतु',
        'report_title': '📝 प्रतिवेदनम्', 'report_btn': 'AI प्रतिवेदनं 📋',
        'ask_btn': 'AI पृच्छतु 🤖', 'thinking': 'AI चिन्तयति...',
        'generating': 'रच्यते...', 'history': '📜 संवाद',
        'voice_btn': '🎤 वदतु', 'listening': '🎤 शृणोति...',
        'heard': 'श्रुतम्', 'no_speech': 'न श्रुता!',
        'type_question': 'लिखतु:', 'chat_title': '💬 AI संवादः',
        'chat_hello': '👋 नमस्ते!', 'chat_placeholder': 'लिखतु...',
        'chat_send': 'प्रेषयतु ➤', 'chat_clear': 'शोधयतु 🗑️', 'lang_label': '🌍 भाषा',
        'no_delay': '✅ सर्वाणि यन्त्राणि सामान्यानि!', 'sidebar_desc': 'AI यन्त्र विश्लेषणम्',
        'suggestions': ['कस्य यन्त्रस्य जोखिम?', 'औसत स्वास्थ्यम्?', 'सर्वोच्च ताप?', 'अनुशंसा?'],
        'report_prompt': 'संस्कृते यन्त्र प्रतिवेदनं लिखतु।',
        'ml_training': '🤖 ML तालीम...', 'ml_ready': '✅ मॉडल सिद्धम्!',
        'tab1': '🔮 विफलता', 'tab2': '🌡️ ताप vs कम्पन',
        'tab3': '💚 स्वास्थ्य', 'tab4': '⏱️ रनटाइम', 'tab5': '🏭 यन्त्र जोखिम',
    },
    'Konkani': {
        'code': 'kok-IN', 'welcome': 'स्वागत', 'name_input': 'नांव घालात:',
        'upload': 'CSV अपलोड करात', 'sample': '📋 नमुनो डेटा!',
        'kpi': '📊 कामगिरी सूचक', 'risk': '🚨 मशीन जोखीम',
        'charts': '📈 विश्लेषण', 'ai_section': '💬 AI विचारात',
        'report_title': '📝 AI अहवाल', 'report_btn': 'अहवाल 📋',
        'ask_btn': 'AI विचारात 🤖', 'thinking': 'AI विचार करता...',
        'generating': 'तयार जाता...', 'history': '📜 इतिहास',
        'voice_btn': '🎤 सांगात', 'listening': '🎤 आयकतां...',
        'heard': 'आयकलें', 'no_speech': 'आवाज ना!',
        'type_question': 'टायप करात:', 'chat_title': '💬 AI बोट',
        'chat_hello': '👋 देव बरें करूं!', 'chat_placeholder': 'टायप...',
        'chat_send': 'धाडात ➤', 'chat_clear': 'साफ 🗑️', 'lang_label': '🌍 भास',
        'no_delay': '✅ सगळ्यो मशीनी सामान्य!', 'sidebar_desc': 'AI मशीन विश्लेषण',
        'suggestions': ['कोणाक चड जोखीम?', 'सरासरी आरोग्य?', 'सर्वात चड ताप?', 'उपाय?'],
        'report_prompt': 'कोंकणींत अहवाल लिखात।',
        'ml_training': '🤖 ML तालीम...', 'ml_ready': '✅ मॉडल तयार!',
        'tab1': '🔮 अपयश', 'tab2': '🌡️ ताप vs कंपन',
        'tab3': '💚 आरोग्य', 'tab4': '⏱️ रनटाइम', 'tab5': '🏭 मशीन जोखीम',
    },
    'Manipuri': {
        'code': 'mni-IN', 'welcome': 'Yaiskang', 'name_input': 'Mina pi:',
        'upload': 'Factory CSV upload tou', 'sample': '📋 Sample data!',
        'kpi': '📊 KPIs', 'risk': '🚨 Machine Risk',
        'charts': '📈 Analytics', 'ai_section': '💬 AI da dong',
        'report_title': '📝 AI Report', 'report_btn': 'Report 📋',
        'ask_btn': 'AI dong 🤖', 'thinking': 'AI chanba...',
        'generating': 'Report touri...', 'history': '📜 Chat History',
        'voice_btn': '🎤 Haibak', 'listening': '🎤 Chatte...',
        'heard': 'Chatkhre', 'no_speech': 'Speech mateng!',
        'type_question': 'Question type tou:', 'chat_title': '💬 AI Bot',
        'chat_hello': '👋 Khurumjari!', 'chat_placeholder': 'Type...',
        'chat_send': 'Thong ➤', 'chat_clear': 'Saf 🗑️', 'lang_label': '🌍 Language',
        'no_delay': '✅ All machines normal!', 'sidebar_desc': 'AI Predictive Maintenance',
        'suggestions': ['High risk machines?', 'Avg health?', 'Top temperature?', 'Recommendations?'],
        'report_prompt': 'Write maintenance report in Manipuri.',
        'ml_training': '🤖 ML training...', 'ml_ready': '✅ Model ready!',
        'tab1': '🔮 Failure', 'tab2': '🌡️ Temp vs Vibration',
        'tab3': '💚 Health', 'tab4': '⏱️ Runtime', 'tab5': '🏭 Machine Risk',
    },
    'Bodo': {
        'code': 'brx-IN', 'welcome': 'Swargiyari', 'name_input': 'Nwngni ming de:',
        'upload': 'Factory CSV upload hou', 'sample': '📋 Sample data!',
        'kpi': '📊 KPIs', 'risk': '🚨 Machine Risk',
        'charts': '📈 Analytics', 'ai_section': '💬 AI da phang',
        'report_title': '📝 AI Report', 'report_btn': 'Report 📋',
        'ask_btn': 'AI phang 🤖', 'thinking': 'AI donfwr...',
        'generating': 'Report houfwr...', 'history': '📜 Chat History',
        'voice_btn': '🎤 Ha', 'listening': '🎤 Abol...',
        'heard': 'Abolfwr', 'no_speech': 'Speech nei!',
        'type_question': 'Question type hou:', 'chat_title': '💬 AI Bot',
        'chat_hello': '👋 Bwisagi!', 'chat_placeholder': 'Type...',
        'chat_send': 'Thang ➤', 'chat_clear': 'Saf 🗑️', 'lang_label': '🌍 Language',
        'no_delay': '✅ All machines normal!', 'sidebar_desc': 'AI Predictive Maintenance',
        'suggestions': ['High risk machines?', 'Avg health?', 'Top temp?', 'Recommendations?'],
        'report_prompt': 'Write maintenance report in Bodo.',
        'ml_training': '🤖 ML training...', 'ml_ready': '✅ Model ready!',
        'tab1': '🔮 Failure', 'tab2': '🌡️ Temp vs Vibration',
        'tab3': '💚 Health', 'tab4': '⏱️ Runtime', 'tab5': '🏭 Machine Risk',
    },
}

# ══════════════════════════════════════════════════════════════
# HELPER FUNCTIONS  (must be before sidebar/UI calls)
# ══════════════════════════════════════════════════════════════
def ask_groq_fn(prompt, max_tokens=1024):
    resp = client.chat.completions.create(
        model=MODEL,
        messages=[{'role': 'user', 'content': prompt}],
        max_tokens=max_tokens
    )
    return resp.choices[0].message.content.strip()

def ask_groq_stream(prompt, max_tokens=1024):
    """Stream Groq response word-by-word using st.write_stream."""
    def _gen():
        stream = client.chat.completions.create(
            model=MODEL,
            messages=[{'role': 'user', 'content': prompt}],
            max_tokens=max_tokens,
            stream=True
        )
        for chunk in stream:
            delta = chunk.choices[0].delta.content
            if delta:
                yield delta
    return _gen

@st.cache_resource
def load_saved_model():
    if os.path.exists('rf_model.pkl'):
        with open('rf_model.pkl', 'rb') as f:
            return pickle.load(f)
    return None

def train_on_data(df):
    """Train Random Forest directly on uploaded data if it has a Failure column."""
    if not ML_AVAILABLE:
        return None, "scikit-learn not installed"
    numeric_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c != 'Failure']
    if 'Failure' not in df.columns or len(numeric_cols) < 2:
        return None, "Need numeric sensor columns + Failure column"
    X = df[numeric_cols].fillna(df[numeric_cols].median())
    y = df['Failure']
    if y.nunique() < 2:
        return None, "Need both 0 and 1 values in Failure column"
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    model = RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    acc = round(model.score(X_test, y_test) * 100, 1)
    return {'model': model, 'features': numeric_cols, 'accuracy': acc}, None

def run_prediction(df, model_data):
    """Run ML predictions and add Risk_Level column."""
    if model_data is None:
        return df, False
    model    = model_data['model']
    features = model_data['features']
    le       = model_data.get('label_encoder')
    if 'Machine_Type_enc' in features:
        if 'Machine_Type' in df.columns and le is not None:
            known_types = list(le.classes_)
            df = df.copy()
            df['Machine_Type'] = df['Machine_Type'].apply(
                lambda x: x if x in known_types else known_types[0]
            )
            df['Machine_Type_enc'] = le.transform(df['Machine_Type'])
        else:
            df = df.copy()
            df['Machine_Type_enc'] = 0
    valid_features = [f for f in features if f in df.columns]
    if len(valid_features) < 2:
        return df, False
    X = df[valid_features].fillna(df[valid_features].median())
    df = df.copy()
    df['Failure_Probability_pct'] = (model.predict_proba(X)[:, 1] * 100).round(1)
    df['Risk_Level'] = pd.cut(
        df['Failure_Probability_pct'],
        bins=[0, 30, 60, 100],
        labels=['LOW', 'MEDIUM', 'HIGH']
    )
    return df, True

# ══════════════════════════════════════════════════════════════
# PAGE CONFIG
# ══════════════════════════════════════════════════════════════
st.set_page_config(
    page_title='AutoAnalyst — Predictive Maintenance',
    page_icon='⚙️', layout='wide'
)

# ── Premium CSS ───────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700;800&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

/* Animated hero gradient */
@keyframes gradientShift {
  0%   { background-position: 0% 50%; }
  50%  { background-position: 100% 50%; }
  100% { background-position: 0% 50%; }
}

/* Glassmorphism metric cards */
[data-testid="metric-container"] {
  background: linear-gradient(135deg, rgba(249,115,22,0.08) 0%, rgba(22,33,62,0.7) 100%);
  border: 1px solid rgba(249,115,22,0.25);
  border-radius: 14px;
  padding: 16px 20px;
  backdrop-filter: blur(12px);
  transition: transform 0.2s ease, box-shadow 0.2s ease;
}
[data-testid="metric-container"]:hover {
  transform: translateY(-3px);
  box-shadow: 0 8px 32px rgba(249,115,22,0.25);
}
[data-testid="stMetricValue"] { font-size: 1.8rem !important; font-weight: 800; }

/* Pulse animation for HIGH risk alerts */
@keyframes pulse {
  0%, 100% { box-shadow: 0 0 0 0 rgba(239,68,68,0.4); }
  50%       { box-shadow: 0 0 0 8px rgba(239,68,68,0); }
}
.high-risk-pulse {
  animation: pulse 2s infinite;
  border-radius: 8px;
}

/* Button polish */
button[kind="primary"] {
  background: linear-gradient(135deg, #F97316, #ea580c) !important;
  border: none !important;
  border-radius: 10px !important;
  font-weight: 700 !important;
  transition: all 0.2s ease !important;
}
button[kind="primary"]:hover {
  transform: translateY(-2px);
  box-shadow: 0 6px 20px rgba(249,115,22,0.45) !important;
}

/* Sidebar premium */
[data-testid="stSidebar"] {
  background: linear-gradient(180deg, #0d0d1a 0%, #161625 100%);
  border-right: 1px solid rgba(249,115,22,0.15);
}

/* Tab styling */
button[data-baseweb="tab"] {
  border-radius: 8px 8px 0 0 !important;
  font-weight: 600 !important;
}

/* Card sections */
.section-card {
  background: linear-gradient(135deg, rgba(22,22,37,0.9) 0%, rgba(13,13,26,0.95) 100%);
  border: 1px solid rgba(249,115,22,0.15);
  border-radius: 16px;
  padding: 20px 24px;
  margin: 12px 0;
  backdrop-filter: blur(8px);
}

/* Dividers */
hr { border-color: rgba(249,115,22,0.2) !important; }
</style>
""", unsafe_allow_html=True)

# ── Language selector ─────────────────────────────────────────
lang = st.sidebar.selectbox('🌍 Select Language', list(LANGUAGES.keys()))
txt  = LANGUAGES[lang]

# ── Sidebar branding ──────────────────────────────────────────
st.sidebar.markdown(f"""
<div style='text-align:center; padding:10px 0;'>
    <span style='font-size:2.5rem;'>⚙️</span><br>
    <span style='font-size:1.3rem; font-weight:700; color:#F97316;'>AutoAnalyst</span><br>
    <span style='font-size:0.75rem; color:#aaa;'>{txt['sidebar_desc']}</span>
</div>
""", unsafe_allow_html=True)
st.sidebar.markdown("---")

# ── Sidebar chatbot ───────────────────────────────────────────
with st.sidebar.expander(txt['chat_title'], expanded=False):
    if 'chat_history' not in st.session_state:
        st.session_state.chat_history = [{'role': 'bot', 'msg': txt['chat_hello']}]
    for chat in st.session_state.chat_history:
        prefix = "🤖" if chat['role'] == 'bot' else "👤"
        st.markdown(f"{prefix} {chat['msg']}")
    popup_q = st.text_input(txt['chat_placeholder'], key='popup_input', label_visibility='collapsed')
    c1, c2  = st.columns(2)
    with c1:
        if st.button(txt['chat_send'], key='popup_send') and popup_q:
            st.session_state.chat_history.append({'role': 'user', 'msg': popup_q})
            ctx    = st.session_state.get('df_summary', 'No data loaded.')
            answer = ask_groq_fn(
                f"You are an expert predictive maintenance engineer.\n"
                f"Data:\n{ctx}\nAnswer in {lang}: {popup_q}"
            )
            st.session_state.chat_history.append({'role': 'bot', 'msg': answer})
            st.rerun()
    with c2:
        if st.button(txt['chat_clear'], key='popup_clear'):
            st.session_state.chat_history = [{'role': 'bot', 'msg': txt['chat_hello']}]
            st.rerun()

# ── Sidebar: Cost Savings Estimator ──────────────────────────
# (rendered after df is loaded below; cached in session_state)
st.sidebar.markdown("---")
st.sidebar.markdown("### 💰 Cost Savings Estimator")
DOWNTIME_COST = st.sidebar.number_input(
    "Cost per hour of downtime (₹ / $)",
    min_value=1000, max_value=10_000_000,
    value=50_000, step=5000,
    help="Enter what one hour of unplanned downtime costs your plant"
)
AVG_DOWNTIME_HOURS = st.sidebar.number_input(
    "Avg downtime per failure (hours)",
    min_value=1, max_value=500, value=8, step=1
)

# (Helper functions moved above page config — see above)

# ══════════════════════════════════════════════════════════════
# HERO HEADER
# ══════════════════════════════════════════════════════════════
st.markdown("""
<div style='
  background: linear-gradient(135deg, #0d0d1a 0%, #1a1040 35%, #2a0a00 70%, #0d0d1a 100%);
  background-size: 400% 400%;
  animation: gradientShift 8s ease infinite;
  padding: 2.5rem 3rem;
  border-radius: 20px;
  margin-bottom: 2rem;
  border: 1px solid rgba(249,115,22,0.3);
  box-shadow: 0 0 60px rgba(249,115,22,0.12), inset 0 1px 0 rgba(255,255,255,0.05);
'>
  <div style='display:flex; align-items:center; gap:1.5rem;'>
    <div style='
      background: linear-gradient(135deg, #F97316, #ea580c);
      border-radius: 16px;
      width: 72px; height: 72px;
      display: flex; align-items: center; justify-content: center;
      font-size: 2.3rem;
      box-shadow: 0 8px 32px rgba(249,115,22,0.4);
      flex-shrink: 0;
    '>⚙️</div>
    <div>
      <h1 style='color:#F97316; margin:0; font-size:2.4rem; font-weight:800;
                 letter-spacing:-0.5px; line-height:1;'>AutoAnalyst</h1>
      <p style='color:#fdba74; margin:6px 0 2px 0; font-size:1.05rem; font-weight:600;'>
        AI-Powered Predictive Maintenance Platform
      </p>
      <p style='color:#6b7280; margin:0; font-size:0.82rem;'>
        📤 Upload sensor data  ›  🤖 Train ML model  ›  🔥 Detect failures  ›  🛡️ Prevent downtime
      </p>
    </div>
    <div style='margin-left:auto; text-align:right; display:flex; flex-direction:column; gap:6px;'>
      <span style='background:rgba(249,115,22,0.15); color:#F97316; padding:4px 12px;
                   border-radius:20px; font-size:0.75rem; font-weight:700;
                   border:1px solid rgba(249,115,22,0.3);'>16 LANGUAGES</span>
      <span style='background:rgba(34,197,94,0.1); color:#22c55e; padding:4px 12px;
                   border-radius:20px; font-size:0.75rem; font-weight:700;
                   border:1px solid rgba(34,197,94,0.3);'>AI POWERED</span>
      <span style='background:rgba(99,102,241,0.1); color:#818cf8; padding:4px 12px;
                   border-radius:20px; font-size:0.75rem; font-weight:700;
                   border:1px solid rgba(99,102,241,0.3);'>RANDOM FOREST ML</span>
    </div>
  </div>
</div>
""", unsafe_allow_html=True)

# ── Name input ────────────────────────────────────────────────
name = st.text_input(txt['name_input'])
if not name:
    st.stop()
st.success(f"{txt['welcome']}, {name}! 👷")

# ══════════════════════════════════════════════════════════════
# CSV UPLOAD
# ══════════════════════════════════════════════════════════════
st.markdown(f"### 📂 {txt['upload']}")
uploaded = st.file_uploader(
    txt['upload'], type='csv',
    help="Best columns: Machine_ID, Machine_Type, Temperature_C, Vibration_mms, Pressure_bar, RPM, Current_A, Oil_Level_pct, Runtime_Hours, Health_Score, Failure"
)

if uploaded:
    df = pd.read_csv(uploaded)
    st.success(f"✅ Loaded **{len(df)} records** | **{len(df.columns)} columns detected**")
else:
    sample_path = 'factory_sensor_data.csv'
    if os.path.exists(sample_path):
        df = pd.read_csv(sample_path)
        st.info(txt['sample'])
    else:
        st.error("No data found. Please upload a CSV file.")
        st.stop()

# ══════════════════════════════════════════════════════════════
# SMART COLUMN MAPPER
# ══════════════════════════════════════════════════════════════
REQUIRED_COLS = {
    "Temperature_C":  "🌡️ Temperature",
    "Vibration_mms":  "📳 Vibration",
    "Pressure_bar":   "💨 Pressure",
    "RPM":            "⚙️ RPM / Speed",
    "Current_A":      "⚡ Current / Power",
    "Oil_Level_pct":  "🛢️ Oil / Fluid Level",
    "Runtime_Hours":  "⏱️ Runtime / Operating Hours",
    "Health_Score":   "💚 Health / Condition Score",
    "Failure":        "🚨 Failure / Target (0 or 1)",
    "Machine_ID":     "🏭 Machine ID",
    "Machine_Type":   "🔧 Machine Type",
}

# Check which required columns are missing
missing_cols = [c for c in REQUIRED_COLS if c not in df.columns]

if uploaded and missing_cols:
    st.warning(f"⚠️ **{len(missing_cols)} columns need mapping** — Your CSV has different column names. Let's fix that!")

    with st.expander("🔧 Column Mapper — Map Your CSV Columns", expanded=True):
        st.markdown("**Map your CSV columns to the app's expected columns:**")
        st.markdown("*(Select 'Skip' if your CSV doesn't have that data)*")

        csv_cols       = ["-- Skip --"] + list(df.columns)
        mapping        = {}
        col1, col2     = st.columns(2)

        for i, (app_col, label) in enumerate(REQUIRED_COLS.items()):
            if app_col in df.columns:
                mapping[app_col] = app_col  # already exists
                continue

            # Auto-suggest best match
            auto_match = "-- Skip --"
            lower_cols = [c.lower() for c in df.columns]
            hints = {
                "Temperature_C":  ["temp", "temperature", "air_temp", "process_temp"],
                "Vibration_mms":  ["vibrat", "vib", "noise"],
                "Pressure_bar":   ["pressure", "torque", "force"],
                "RPM":            ["rpm", "speed", "rotation", "rotational"],
                "Current_A":      ["current", "power", "amp", "watt"],
                "Oil_Level_pct":  ["oil", "fluid", "lubri"],
                "Runtime_Hours":  ["runtime", "hours", "wear", "age", "tool_wear"],
                "Health_Score":   ["health", "condition", "score", "quality"],
                "Failure":        ["fail", "target", "label", "breakdown", "error"],
                "Machine_ID":     ["id", "machine", "uid", "unit"],
                "Machine_Type":   ["type", "category", "kind", "variant"],
            }
            for hint in hints.get(app_col, []):
                for j, lc in enumerate(lower_cols):
                    if hint in lc:
                        auto_match = df.columns[j]
                        break
                if auto_match != "-- Skip --":
                    break

            # Show in alternating columns
            target_col = col1 if i % 2 == 0 else col2
            with target_col:
                selected = st.selectbox(
                    label,
                    csv_cols,
                    index=csv_cols.index(auto_match) if auto_match in csv_cols else 0,
                    key=f"map_{app_col}"
                )
                if selected != "-- Skip --":
                    mapping[app_col] = selected

        # Apply mapping button
        if st.button("✅ Apply Column Mapping", type="primary"):
            # Rename columns
            reverse_map = {v: k for k, v in mapping.items() if v != k}
            df = df.rename(columns=reverse_map)

            # Fix Temperature — if Kelvin convert to Celsius
            if "Temperature_C" in df.columns and df["Temperature_C"].mean() > 200:
                df["Temperature_C"] = (df["Temperature_C"] - 273.15).round(1)
                st.info("🌡️ Temperature converted from Kelvin to Celsius automatically!")

            # Add missing columns with smart defaults
            if "Vibration_mms"  not in df.columns: df["Vibration_mms"]  = 0.5
            if "Current_A"      not in df.columns: df["Current_A"]       = 12.0
            if "Oil_Level_pct"  not in df.columns: df["Oil_Level_pct"]   = 75.0
            if "Health_Score"   not in df.columns:
                if "Failure" in df.columns:
                    df["Health_Score"] = (100 - df["Failure"] * 50).clip(0, 100)
                else:
                    df["Health_Score"] = 80.0
            if "Maintenance_Due" not in df.columns:
                df["Maintenance_Due"] = df.get("Failure", 0)
            if "Location"       not in df.columns: df["Location"]        = "Plant-A"
            if "Machine_Type"   not in df.columns: df["Machine_Type"]    = "Machine"
            if "Machine_ID"     not in df.columns: df["Machine_ID"]      = [f"M{str(i).zfill(3)}" for i in range(1, len(df)+1)]

            st.session_state['mapped_df'] = df
            st.success("✅ Columns mapped successfully! Scroll down to see results.")
            st.rerun()

    # Use mapped df if available
    if 'mapped_df' in st.session_state:
        df = st.session_state['mapped_df']

elif not uploaded:
    # Clear mapped df when no file uploaded
    if 'mapped_df' in st.session_state:
        del st.session_state['mapped_df']
else:
    # All columns present — clear any old mapping
    if 'mapped_df' in st.session_state:
        del st.session_state['mapped_df']
    st.success("✅ All columns detected automatically — no mapping needed!")

with st.expander("📄 Raw Data Preview", expanded=False):
    st.dataframe(df, use_container_width=True)

# ══════════════════════════════════════════════════════════════
# ML MODEL — train on uploaded data OR load saved model
# ══════════════════════════════════════════════════════════════
model_data   = None
has_ml       = False
ml_accuracy  = None

saved_model = load_saved_model()

if saved_model:
    df, has_ml = run_prediction(df, saved_model)
    ml_accuracy = saved_model.get('accuracy', None)
    st.sidebar.success(f"✅ ML Model loaded! (Pre-trained)")
elif 'Failure' in df.columns and ML_AVAILABLE:
    with st.spinner(txt['ml_training']):
        trained, err = train_on_data(df)
    if trained:
        df, has_ml = run_prediction(df, trained)
        ml_accuracy = trained['accuracy']
        st.sidebar.success(f"{txt['ml_ready']} Accuracy: {ml_accuracy}%")
    else:
        st.sidebar.warning(f"ML skipped: {err}")
else:
    st.sidebar.info("💡 Add a 'Failure' column (0/1) to enable ML training.")

# Save df summary for chatbot context
summary_cols = [c for c in ['Machine_ID','Temperature_C','Vibration_mms',
                              'Runtime_Hours','Health_Score','Failure_Probability_pct','Risk_Level'] if c in df.columns]
st.session_state.df_summary = df[summary_cols].head(30).to_string() if summary_cols else df.head(20).to_string()

# ══════════════════════════════════════════════════════════════
# KPI DASHBOARD
# ══════════════════════════════════════════════════════════════
st.markdown(f"### {txt['kpi']}")

total_machines = df['Machine_ID'].nunique() if 'Machine_ID' in df.columns else len(df)
avg_temp       = round(df['Temperature_C'].mean(), 1) if 'Temperature_C' in df.columns else 'N/A'
avg_runtime    = round(df['Runtime_Hours'].mean(), 0) if 'Runtime_Hours' in df.columns else 'N/A'
avg_health     = round(df.groupby('Machine_ID')['Health_Score'].mean().mean(), 1) if ('Health_Score' in df.columns and 'Machine_ID' in df.columns) else (round(df['Health_Score'].mean(), 1) if 'Health_Score' in df.columns else 'N/A')

if has_ml:
    high_risk = df[df['Risk_Level'] == 'HIGH']['Machine_ID'].nunique() if 'Machine_ID' in df.columns else len(df[df['Risk_Level'] == 'HIGH'])
    med_risk  = df[df['Risk_Level'] == 'MEDIUM']['Machine_ID'].nunique() if 'Machine_ID' in df.columns else len(df[df['Risk_Level'] == 'MEDIUM'])
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("🏭 Machines",         total_machines)
    k2.metric("🔴 HIGH Risk",         high_risk,    delta=f"{high_risk} critical", delta_color="inverse")
    k3.metric("🟡 MEDIUM Risk",       med_risk)
    k4.metric("💚 Avg Health",        f"{avg_health}%" if avg_health != 'N/A' else 'N/A')
    k5.metric("🌡️ Avg Temp",         f"{avg_temp}°C")
    k6.metric("🤖 ML Accuracy",       f"{ml_accuracy}%" if ml_accuracy else "N/A")
else:
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("🏭 Machines",     total_machines)
    k2.metric("🌡️ Avg Temp",    f"{avg_temp}°C")
    k3.metric("⏱️ Avg Runtime",  f"{avg_runtime} hrs")
    k4.metric("💚 Avg Health",   f"{avg_health}%" if avg_health != 'N/A' else 'N/A')

# ══════════════════════════════════════════════════════════════
# RISK ALERTS
# ══════════════════════════════════════════════════════════════
st.markdown(f"### {txt['risk']}")

if has_ml:
    high_df = df[df['Risk_Level'] == 'HIGH'].sort_values('Failure_Probability_pct', ascending=False)
    if 'Machine_ID' in high_df.columns:
        high_df = high_df.drop_duplicates(subset='Machine_ID', keep='first').reset_index(drop=True)
    else:
        high_df = high_df.reset_index(drop=True)
    med_df  = df[df['Risk_Level'] == 'MEDIUM']
    if 'Machine_ID' in med_df.columns:
        med_df = med_df.drop_duplicates(subset='Machine_ID', keep='first').reset_index(drop=True)
    low_cnt = total_machines - high_risk - len(med_df)

    if len(high_df) > 0:
        st.error(f"⚠️ **{len(high_df)} machine(s) at HIGH risk of failure!**")
        with st.expander(f"🔴 View all {len(high_df)} HIGH-risk machines", expanded=True):
            for _, row in high_df.iterrows():
                reasons = []
                if row.get('Temperature_C', 0) > 90:    reasons.append(f"🌡️ Temp={row['Temperature_C']}°C")
                if row.get('Vibration_mms', 0) > 1.0:   reasons.append(f"📳 Vibration={row['Vibration_mms']}")
                if row.get('Runtime_Hours', 0) > 7000:  reasons.append(f"⏱️ Runtime={row['Runtime_Hours']}h")
                if row.get('Oil_Level_pct', 100) < 30:  reasons.append(f"🛢️ Oil={row['Oil_Level_pct']}%")
                if row.get('Health_Score', 100) < 40:   reasons.append(f"💔 Health={row['Health_Score']}%")
                reason_str = " | ".join(reasons) if reasons else "Multiple sensor anomalies"
                machine    = row.get('Machine_ID', 'Unknown')
                mtype      = row.get('Machine_Type', '')
                prob       = row.get('Failure_Probability_pct', 0)
                col_alert, col_btn = st.columns([5, 1])
                with col_alert:
                    st.error(f"🔴 **{machine}** ({mtype}) — Failure Probability: **{prob}%** | {reason_str}")
                with col_btn:
                    if st.button("🤖 Diagnose", key=f"diag_{machine}"):
                        with st.spinner(f"Analysing {machine}..."):
                            diag_prompt = (
                                f"You are a senior predictive maintenance engineer.\n"
                                f"Machine: {machine} ({mtype}) | Failure Probability: {prob}%\n"
                                f"Sensor readings: {reason_str}\n\n"
                                f"Give exactly 3 specific, actionable corrective actions "
                                f"for this machine in {lang}. Be concise and technical."
                            )
                            st.info(ask_groq_fn(diag_prompt, max_tokens=400))

        st.download_button(
            "⬇️ Download HIGH Risk Machines CSV",
            data=high_df.to_csv(index=False).encode('utf-8'),
            file_name="high_risk_machines.csv", mime="text/csv"
        )
        if len(med_df) > 0:
            st.warning(f"🟡 **{len(med_df)} machine(s) at MEDIUM risk** — schedule inspection soon.")
    else:
        st.success(txt['no_delay'])
    st.info(f"🟢 **{low_cnt} machines at LOW risk** — operating normally.")

else:
    # Fallback: rule-based alerts using thresholds
    alerts = []
    if 'Temperature_C' in df.columns:
        hot = df[df['Temperature_C'] > 90]
        for _, r in hot.iterrows():
            alerts.append(f"🌡️ **{r.get('Machine_ID','?')}** — Temperature critical: {r['Temperature_C']}°C")
    if 'Vibration_mms' in df.columns:
        vib = df[df['Vibration_mms'] > 1.0]
        for _, r in vib.iterrows():
            alerts.append(f"📳 **{r.get('Machine_ID','?')}** — Vibration high: {r['Vibration_mms']} mm/s")
    if 'Oil_Level_pct' in df.columns:
        oil = df[df['Oil_Level_pct'] < 30]
        for _, r in oil.iterrows():
            alerts.append(f"🛢️ **{r.get('Machine_ID','?')}** — Oil level low: {r['Oil_Level_pct']}%")
    if alerts:
        st.error(f"⚠️ **{len(alerts)} alert(s) detected (rule-based):**")
        for a in alerts[:20]:
            st.error(a)
    else:
        st.success(txt['no_delay'])

# ══════════════════════════════════════════════════════════════
# DAYS-TO-FAILURE ESTIMATOR + COST SAVINGS
# ══════════════════════════════════════════════════════════════
if has_ml and 'Failure_Probability_pct' in df.columns:
    with st.expander("⏳ Predicted Days-to-Failure & 💰 Cost Savings", expanded=True):
        st.markdown("##### ⏳ Estimated Days-to-Failure for HIGH Risk Machines")
        st.caption("Formula: Days = (100 − Failure%) / Failure% × 30  — a heuristic estimate for planning purposes.")
        if 'Machine_ID' in df.columns:
            dtf_df = df[df['Risk_Level'] == 'HIGH'].drop_duplicates(subset='Machine_ID', keep='first').copy()
        else:
            dtf_df = df[df['Risk_Level'] == 'HIGH'].copy()
        if len(dtf_df) > 0:
            dtf_df['Days_to_Failure'] = ((100 - dtf_df['Failure_Probability_pct']) /
                                          dtf_df['Failure_Probability_pct'].clip(lower=1) * 30).round(1)
            dtf_df['Priority'] = dtf_df['Days_to_Failure'].apply(
                lambda d: '🔴 URGENT (<7 days)' if d < 7 else ('🟠 Soon (<30 days)' if d < 30 else '🟡 Monitor')
            )
            display_cols = [c for c in ['Machine_ID', 'Machine_Type', 'Failure_Probability_pct',
                                         'Days_to_Failure', 'Priority'] if c in dtf_df.columns]
            st.dataframe(
                dtf_df[display_cols].sort_values('Days_to_Failure').reset_index(drop=True),
                use_container_width=True,
                hide_index=True
            )

            # Cost Savings Panel
            st.markdown("---")
            st.markdown("##### 💰 Estimated Cost Savings from Preventing Failures")
            n_preventable     = len(dtf_df)
            total_saved_cost  = n_preventable * AVG_DOWNTIME_HOURS * DOWNTIME_COST
            col_s1, col_s2, col_s3 = st.columns(3)
            col_s1.metric("🔴 HIGH Risk Machines",   f"{n_preventable}")
            col_s2.metric("⏱️ Avg Downtime Prevented", f"{n_preventable * AVG_DOWNTIME_HOURS} hrs")
            col_s3.metric("💸 Estimated Savings",
                          f"₹{total_saved_cost:,.0f}" if DOWNTIME_COST >= 1000 else f"${total_saved_cost:,.0f}",
                          delta="By preventing all HIGH-risk failures")
        else:
            st.success("✅ No HIGH-risk machines detected — fleet is healthy!")

# ══════════════════════════════════════════════════════════════
# 🔔 FEATURE 1 — REAL-TIME ANOMALY DETECTION
# Scans every sensor reading against safe thresholds.
# Flags machines with multiple simultaneous anomalies — those
# are the ones most likely to fail soon even if ML score is MEDIUM.
# ══════════════════════════════════════════════════════════════
if IS_FACTORY := all(c in df.columns for c in ['Temperature_C', 'Vibration_mms']):
    pass  # IS_FACTORY set for use below

if all(c in df.columns for c in ['Temperature_C', 'Vibration_mms', 'Machine_ID']):
    with st.expander("🔔 Real-Time Anomaly Detection", expanded=False):
        st.markdown("##### 🔔 Multi-Sensor Anomaly Scanner")
        st.caption(
            "Each machine is checked across ALL sensors simultaneously. "
            "A machine breaching 3+ thresholds at once is flagged as a compound anomaly — "
            "often more dangerous than a single-sensor alert."
        )

        # ── Thresholds ──────────────────────────────────────────
        THRESHOLDS = {
            'Temperature_C':  ('>', 90,   '🌡️ Overheating',      '°C'),
            'Vibration_mms':  ('>', 1.0,  '📳 Excess Vibration',  'mm/s'),
            'Pressure_bar':   ('>', 42,   '💨 Over-Pressure',     'bar'),
            'Current_A':      ('>', 18,   '⚡ High Current',      'A'),
            'Oil_Level_pct':  ('<', 30,   '🛢️ Low Oil',          '%'),
            'Runtime_Hours':  ('>', 7000, '⏱️ High Runtime',     'hrs'),
            'Health_Score':   ('<', 50,   '💔 Poor Health',       '%'),
        }

        # ── Per-machine anomaly scoring ──────────────────────────
        latest = df.copy()
        if 'Machine_ID' in latest.columns:
            latest = latest.sort_values('Runtime_Hours', ascending=False)\
                           .drop_duplicates(subset='Machine_ID', keep='first')

        anomaly_records = []
        for _, row in latest.iterrows():
            hits = []
            for col, (op, threshold, label, unit) in THRESHOLDS.items():
                if col not in row.index:
                    continue
                val = row[col]
                breached = (val > threshold) if op == '>' else (val < threshold)
                if breached:
                    hits.append(f"{label}: {val}{unit}")
            anomaly_records.append({
                'Machine_ID':    row.get('Machine_ID', '?'),
                'Machine_Type':  row.get('Machine_Type', '?'),
                'Anomaly_Count': len(hits),
                'Anomalies':     ' | '.join(hits) if hits else '✅ None',
                'Risk_Level':    row.get('Risk_Level', 'N/A'),
                'Failure_Prob':  row.get('Failure_Probability_pct', 'N/A'),
            })

        anomaly_df = pd.DataFrame(anomaly_records).sort_values('Anomaly_Count', ascending=False)

        # ── Compound anomaly alert (3+ sensors) ─────────────────
        compound = anomaly_df[anomaly_df['Anomaly_Count'] >= 3]
        if len(compound) > 0:
            st.error(f"⚠️ **{len(compound)} machine(s) have COMPOUND anomalies (3+ sensors breaching simultaneously)**")
            for _, r in compound.iterrows():
                st.error(
                    f"🔴 **{r['Machine_ID']}** ({r['Machine_Type']}) — "
                    f"{r['Anomaly_Count']} anomalies: {r['Anomalies']}"
                )
        else:
            st.success("✅ No compound anomalies detected — no machine is breaching 3+ thresholds at once.")

        # ── Anomaly leaderboard ──────────────────────────────────
        st.markdown("**Anomaly Count per Machine (sorted worst first):**")
        display_anomaly = anomaly_df[anomaly_df['Anomaly_Count'] > 0].reset_index(drop=True)
        if len(display_anomaly) > 0:
            # Color-code by anomaly count
            def color_anomaly(val):
                if isinstance(val, int):
                    if val >= 3: return 'background-color: #fee2e2; color: #991b1b'
                    if val >= 1: return 'background-color: #fef3c7; color: #92400e'
                return ''
            st.dataframe(
                display_anomaly[['Machine_ID','Machine_Type','Anomaly_Count','Anomalies','Risk_Level']],
                use_container_width=True, hide_index=True
            )

            # Bar chart — anomaly count per machine
            top_anomaly = display_anomaly.head(15)
            fig_anom = px.bar(
                top_anomaly, x='Machine_ID', y='Anomaly_Count',
                color='Anomaly_Count',
                color_continuous_scale=['#22c55e','#f59e0b','#ef4444'],
                title='Top Machines by Simultaneous Anomaly Count',
                labels={'Anomaly_Count': 'Number of Sensors Breaching Threshold'}
            )
            fig_anom.add_hline(y=3, line_dash='dash', line_color='red',
                               annotation_text='Compound Anomaly Threshold')
            fig_anom.update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)',
                                   font=dict(color='#e5e7eb'))
            st.plotly_chart(fig_anom, use_container_width=True)
        else:
            st.success("✅ All machines are within safe sensor thresholds.")

# ══════════════════════════════════════════════════════════════
# 📉 FEATURE 2 — 7-DAY TREND PREDICTION
# Uses the Timestamp column + sensor readings to project
# where each machine's health is heading over the next week.
# Fits a simple linear trend per machine, extrapolates forward.
# ══════════════════════════════════════════════════════════════
if all(c in df.columns for c in ['Machine_ID', 'Health_Score', 'Timestamp']):
    with st.expander("📉 7-Day Trend Prediction", expanded=False):
        st.markdown("##### 📉 Projected Health Score — Next 7 Days")
        st.caption(
            "A linear trend is fitted to each machine's historical Health Score readings. "
            "The dotted line shows the projected trajectory. "
            "Machines projected to drop below 50% health in 7 days are flagged."
        )

        # ── Parse timestamps ─────────────────────────────────────
        trend_df = df.copy()
        trend_df['Timestamp'] = pd.to_datetime(trend_df['Timestamp'], errors='coerce')
        trend_df = trend_df.dropna(subset=['Timestamp', 'Health_Score'])
        trend_df['days_num'] = (trend_df['Timestamp'] - trend_df['Timestamp'].min()).dt.days

        # ── Machine selector ─────────────────────────────────────
        machine_list = sorted(trend_df['Machine_ID'].unique().tolist())
        selected_machines = st.multiselect(
            "Select machines to project (max 6 for readability):",
            machine_list,
            default=machine_list[:min(5, len(machine_list))],
            key='trend_machines'
        )

        if selected_machines:
            fig_trend = go.Figure()
            at_risk_trend = []

            last_day = trend_df['days_num'].max()
            future_days = [last_day + i for i in range(1, 8)]
            last_ts = trend_df['Timestamp'].max()
            future_dates = [last_ts + pd.Timedelta(days=i) for i in range(1, 8)]

            for mid in selected_machines[:6]:
                m_df = trend_df[trend_df['Machine_ID'] == mid].sort_values('days_num')
                if len(m_df) < 2:
                    continue

                x = m_df['days_num'].values
                y = m_df['Health_Score'].values

                # Linear regression (numpy polyfit degree 1)
                coeffs = np.polyfit(x, y, 1)
                slope, intercept = coeffs

                # Historical line
                fig_trend.add_trace(go.Scatter(
                    x=m_df['Timestamp'], y=y,
                    mode='lines+markers', name=f'{mid} (actual)',
                    line=dict(width=2),
                    marker=dict(size=5)
                ))

                # Projected line (dotted)
                proj_y = [slope * d + intercept for d in future_days]
                proj_y_clipped = [max(0, min(100, v)) for v in proj_y]
                fig_trend.add_trace(go.Scatter(
                    x=future_dates, y=proj_y_clipped,
                    mode='lines', name=f'{mid} (forecast)',
                    line=dict(width=2, dash='dot'),
                ))

                # Flag if projected health < 50 within 7 days
                if proj_y_clipped[-1] < 50:
                    at_risk_trend.append({
                        'Machine_ID':        mid,
                        'Current_Health_%':  round(float(y[-1]), 1),
                        'Projected_7d_%':    round(proj_y_clipped[-1], 1),
                        'Daily_Drop':        round(float(slope), 2),
                    })

            # Danger zone shading
            fig_trend.add_hrect(y0=0, y1=50, fillcolor='rgba(239,68,68,0.06)',
                                line_width=0, annotation_text='Danger Zone (<50%)',
                                annotation_position='top left')
            fig_trend.add_hline(y=50, line_dash='dash', line_color='red',
                                annotation_text='Health Danger Threshold')

            fig_trend.update_layout(
                title='Machine Health Score: Historical + 7-Day Forecast',
                xaxis_title='Date', yaxis_title='Health Score (%)',
                yaxis=dict(range=[0, 105]),
                plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)',
                font=dict(color='#e5e7eb'), legend=dict(orientation='h', y=-0.2),
                height=480
            )
            st.plotly_chart(fig_trend, use_container_width=True)

            # ── At-risk summary ──────────────────────────────────
            if at_risk_trend:
                st.error(f"⚠️ **{len(at_risk_trend)} machine(s) projected to enter danger zone within 7 days:**")
                st.dataframe(pd.DataFrame(at_risk_trend), use_container_width=True, hide_index=True)
            else:
                st.success("✅ All selected machines projected to stay above 50% health for the next 7 days.")

            st.caption(
                "📌 **How it works:** A linear regression is fitted to each machine's Health Score over time. "
                "The slope (rise/run) tells us the daily rate of change. "
                "Negative slope = declining health. Projected by extending that line 7 days forward."
            )
        else:
            st.info("Select at least one machine above to see trend projections.")

# ══════════════════════════════════════════════════════════════
# 📅 FEATURE 3 — MAINTENANCE SCHEDULE CALENDAR
# Converts predicted Days-to-Failure into a prioritised
# maintenance schedule. Assigns each machine a recommended
# maintenance date and groups them into weekly slots to avoid
# overloading the maintenance crew.
# ══════════════════════════════════════════════════════════════
if has_ml and 'Failure_Probability_pct' in df.columns and 'Machine_ID' in df.columns:
    with st.expander("📅 Maintenance Schedule Calendar", expanded=False):
        st.markdown("##### 📅 AI-Generated Maintenance Schedule")
        st.caption(
            "Based on predicted failure probability, each machine is assigned a recommended "
            "maintenance date. Machines are grouped into weekly slots to spread the workload "
            "and prevent crew overload."
        )

        # ── Build schedule from failure probability ──────────────
        sched_df = df.drop_duplicates(subset='Machine_ID', keep='first').copy()
        sched_df = sched_df[['Machine_ID'] + [c for c in
            ['Machine_Type','Location','Failure_Probability_pct','Risk_Level',
             'Health_Score','Runtime_Hours'] if c in sched_df.columns]].copy()

        # Days to maintenance = inverse of failure probability
        sched_df['Days_Until_Maintenance'] = (
            (100 - sched_df['Failure_Probability_pct']) /
            sched_df['Failure_Probability_pct'].clip(lower=1) * 30
        ).round(0).astype(int).clip(lower=1, upper=180)

        today = pd.Timestamp.today().normalize()
        sched_df['Scheduled_Date'] = sched_df['Days_Until_Maintenance'].apply(
            lambda d: (today + pd.Timedelta(days=int(d))).strftime('%Y-%m-%d')
        )
        sched_df['Week_Slot'] = sched_df['Days_Until_Maintenance'].apply(
            lambda d: f"Week {max(1, (d // 7) + 1):02d} "
                      f"({(today + pd.Timedelta(days=int(d))).strftime('%b %d')})"
        )
        sched_df['Priority'] = sched_df['Days_Until_Maintenance'].apply(
            lambda d: '🔴 URGENT'   if d <= 7  else
                      '🟠 HIGH'     if d <= 14 else
                      '🟡 MEDIUM'   if d <= 30 else
                      '🟢 ROUTINE'
        )
        sched_df['Maintenance_Action'] = sched_df['Failure_Probability_pct'].apply(
            lambda p: '🛑 Emergency Inspection + Full Overhaul' if p >= 80 else
                      '🔧 Preventive Maintenance + Sensor Check' if p >= 50 else
                      '🔍 Scheduled Inspection'
        )

        sched_df = sched_df.sort_values('Days_Until_Maintenance')

        # ── Filter controls ──────────────────────────────────────
        col_f1, col_f2 = st.columns(2)
        with col_f1:
            priority_filter = st.multiselect(
                "Filter by Priority:",
                ['🔴 URGENT', '🟠 HIGH', '🟡 MEDIUM', '🟢 ROUTINE'],
                default=['🔴 URGENT', '🟠 HIGH', '🟡 MEDIUM', '🟢 ROUTINE'],
                key='sched_priority'
            )
        with col_f2:
            horizon_days = st.slider(
                "Show machines due within (days):", 7, 180, 60, key='sched_horizon'
            )

        filtered_sched = sched_df[
            (sched_df['Priority'].isin(priority_filter)) &
            (sched_df['Days_Until_Maintenance'] <= horizon_days)
        ].reset_index(drop=True)

        # ── Summary KPIs ─────────────────────────────────────────
        sc1, sc2, sc3, sc4 = st.columns(4)
        sc1.metric("🔴 Urgent (≤7d)",  len(sched_df[sched_df['Days_Until_Maintenance'] <= 7]))
        sc2.metric("🟠 High (≤14d)",   len(sched_df[sched_df['Days_Until_Maintenance'] <= 14]))
        sc3.metric("🟡 Medium (≤30d)", len(sched_df[sched_df['Days_Until_Maintenance'] <= 30]))
        sc4.metric("📋 Total Scheduled", len(filtered_sched))

        # ── Gantt-style timeline chart ───────────────────────────
        if len(filtered_sched) > 0:
            color_pri = {
                '🔴 URGENT': '#ef4444',
                '🟠 HIGH':   '#f97316',
                '🟡 MEDIUM': '#f59e0b',
                '🟢 ROUTINE':'#22c55e',
            }
            fig_gantt = px.scatter(
                filtered_sched,
                x='Scheduled_Date',
                y='Machine_ID',
                color='Priority',
                color_discrete_map=color_pri,
                symbol='Priority',
                size_max=14,
                hover_data=[c for c in ['Machine_Type','Failure_Probability_pct',
                                         'Days_Until_Maintenance','Maintenance_Action']
                             if c in filtered_sched.columns],
                title=f'Maintenance Timeline — Next {horizon_days} Days',
            )
            fig_gantt.update_traces(marker=dict(size=14))
            fig_gantt.update_layout(
                plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)',
                font=dict(color='#e5e7eb'),
                xaxis_title='Scheduled Maintenance Date',
                yaxis_title='Machine',
                height=max(400, len(filtered_sched) * 22),
                yaxis=dict(autorange='reversed')
            )
            st.plotly_chart(fig_gantt, use_container_width=True)

            # ── Workload per week bar chart ──────────────────────
            workload = filtered_sched.groupby('Week_Slot').size().reset_index(name='Machines')
            fig_wl = px.bar(
                workload, x='Week_Slot', y='Machines',
                title='Maintenance Workload per Week',
                color='Machines', color_continuous_scale='RdYlGn_r',
                labels={'Week_Slot': 'Week', 'Machines': 'Machines to Maintain'}
            )
            fig_wl.add_hline(y=5, line_dash='dash', line_color='orange',
                             annotation_text='Recommended max 5/week')
            fig_wl.update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)',
                                 font=dict(color='#e5e7eb'))
            st.plotly_chart(fig_wl, use_container_width=True)

            # ── Detailed schedule table ──────────────────────────
            st.markdown("**📋 Full Maintenance Schedule:**")
            display_cols = [c for c in ['Machine_ID','Machine_Type','Priority',
                                         'Scheduled_Date','Days_Until_Maintenance',
                                         'Maintenance_Action','Failure_Probability_pct']
                             if c in filtered_sched.columns]
            st.dataframe(filtered_sched[display_cols], use_container_width=True, hide_index=True)

            # ── Download schedule ────────────────────────────────
            st.download_button(
                "⬇️ Download Maintenance Schedule CSV",
                data=filtered_sched[display_cols].to_csv(index=False).encode('utf-8'),
                file_name="maintenance_schedule.csv",
                mime="text/csv"
            )
        else:
            st.success(f"✅ No machines due for maintenance within the next {horizon_days} days.")

# ══════════════════════════════════════════════════════════════
# VISUAL ANALYTICS  (AI-generated profile for non-standard CSVs)
# ══════════════════════════════════════════════════════════════
st.markdown(f"### {txt['charts']}")

IS_FACTORY = all(c in df.columns for c in ['Temperature_C', 'Vibration_mms'])

if IS_FACTORY and has_ml:
    color_map = {'LOW': '#22c55e', 'MEDIUM': '#f59e0b', 'HIGH': '#ef4444'}
    tabs = st.tabs([txt['tab1'], txt['tab2'], txt['tab3'], txt['tab4'], txt['tab5'],
                    '📊 Sensor Heatmap', '🕸️ Machine Deep-Dive'])

    with tabs[0]:  # Failure probability
        top20 = df.nlargest(20, 'Failure_Probability_pct') if 'Machine_ID' in df.columns else df.nlargest(20, 'Failure_Probability_pct')
        fig = px.bar(top20, x='Machine_ID' if 'Machine_ID' in df.columns else top20.index,
                     y='Failure_Probability_pct', color='Risk_Level',
                     color_discrete_map=color_map,
                     title='Top 20 Machines — Failure Probability (%)',
                     labels={'Failure_Probability_pct': 'Failure Probability (%)'})
        fig.add_hline(y=60, line_dash="dash", line_color="red",   annotation_text="HIGH threshold")
        fig.add_hline(y=30, line_dash="dash", line_color="orange",annotation_text="MEDIUM threshold")
        st.plotly_chart(fig, use_container_width=True)

    with tabs[1]:  # Temp vs Vibration
        fig = px.scatter(df, x='Temperature_C', y='Vibration_mms',
                         color='Risk_Level', color_discrete_map=color_map,
                         size='Failure_Probability_pct',
                         hover_data=['Machine_ID'] if 'Machine_ID' in df.columns else None,
                         title='Temperature vs Vibration (bubble = failure probability)',
                         labels={'Temperature_C': 'Temperature (°C)', 'Vibration_mms': 'Vibration (mm/s)'})
        fig.add_vline(x=90,  line_dash="dash", line_color="red",   annotation_text="Temp danger zone")
        fig.add_hline(y=1.0, line_dash="dash", line_color="orange",annotation_text="Vibration limit")
        st.plotly_chart(fig, use_container_width=True)

    with tabs[2]:  # Health distribution
        if 'Health_Score' in df.columns:
            fig = px.histogram(df, x='Health_Score', color='Risk_Level',
                               color_discrete_map=color_map, nbins=20,
                               title='Machine Health Score Distribution')
            st.plotly_chart(fig, use_container_width=True)

    with tabs[3]:  # Runtime
        if 'Runtime_Hours' in df.columns:
            y_col = 'Health_Score' if 'Health_Score' in df.columns else 'Failure_Probability_pct'
            fig = px.scatter(df, x='Runtime_Hours', y=y_col,
                             color='Risk_Level', color_discrete_map=color_map,
                             hover_data=['Machine_ID'] if 'Machine_ID' in df.columns else None,
                             title='Runtime Hours vs Health Score')
            fig.add_vline(x=7000, line_dash="dash", line_color="red", annotation_text="High runtime warning")
            st.plotly_chart(fig, use_container_width=True)

    with tabs[4]:  # Machine type
        if 'Machine_Type' in df.columns:
            risk_type = df.groupby('Machine_Type')['Failure_Probability_pct'].mean().reset_index()
            risk_type.columns = ['Machine_Type', 'Avg_Failure_%']
            fig = px.bar(risk_type.sort_values('Avg_Failure_%', ascending=False),
                         x='Machine_Type', y='Avg_Failure_%',
                         color='Avg_Failure_%', color_continuous_scale='RdYlGn_r',
                         title='Avg Failure Probability by Machine Type (%)')
            st.plotly_chart(fig, use_container_width=True)

    with tabs[5]:  # Sensor correlation heatmap
        sensor_cols = [c for c in ['Temperature_C','Vibration_mms','Pressure_bar',
                                    'RPM','Current_A','Oil_Level_pct','Runtime_Hours',
                                    'Health_Score','Failure_Probability_pct'] if c in df.columns]
        if len(sensor_cols) >= 2:
            corr_matrix = df[sensor_cols].corr()
            fig_heat = go.Figure(data=go.Heatmap(
                z=corr_matrix.values,
                x=corr_matrix.columns.tolist(),
                y=corr_matrix.index.tolist(),
                colorscale='RdBu_r',
                zmid=0,
                text=corr_matrix.round(2).values,
                texttemplate='%{text}',
                showscale=True
            ))
            fig_heat.update_layout(
                title='Sensor Correlation Heatmap',
                height=500
            )
            st.plotly_chart(fig_heat, use_container_width=True)
            st.caption("Strong positive correlations (red) mean sensors rise together; negative (blue) means inverse. Use this to spot redundancy or causal relationships.")
        else:
            st.info("Not enough numeric columns for a heatmap.")

    with tabs[6]:  # Machine deep-dive radar
        if 'Machine_ID' in df.columns:
            machine_ids = sorted(df['Machine_ID'].unique().tolist())
            selected_machine = st.selectbox("🏭 Select Machine for Deep-Dive", machine_ids, key='radar_machine')
            mrow = df[df['Machine_ID'] == selected_machine].iloc[0]

            # Define sensor thresholds (safe max values)
            SAFE_MAX = {
                'Temperature_C': 90, 'Vibration_mms': 1.0, 'Pressure_bar': 42,
                'RPM': 1800, 'Current_A': 18, 'Oil_Level_pct': 100,
                'Runtime_Hours': 7000, 'Health_Score': 100
            }
            radar_cats  = [c for c in SAFE_MAX if c in df.columns]
            radar_vals  = [min(1.0, mrow.get(c, 0) / SAFE_MAX[c]) * 100 for c in radar_cats]
            risk_color  = '#ef4444' if mrow.get('Risk_Level') == 'HIGH' else (
                          '#f59e0b' if mrow.get('Risk_Level') == 'MEDIUM' else '#22c55e')

            fig_radar = go.Figure()
            fig_radar.add_trace(go.Scatterpolar(
                r=radar_vals + [radar_vals[0]],
                theta=radar_cats + [radar_cats[0]],
                fill='toself',
                fillcolor=risk_color.replace('#','rgba(').replace(')',',0.2)') if '#' not in risk_color else f"rgba(239,68,68,0.2)",
                line=dict(color=risk_color, width=2),
                name=selected_machine
            ))
            # Safe zone at 70%
            fig_radar.add_trace(go.Scatterpolar(
                r=[70]*len(radar_cats) + [70],
                theta=radar_cats + [radar_cats[0]],
                fill='toself',
                fillcolor='rgba(34,197,94,0.05)',
                line=dict(color='rgba(34,197,94,0.4)', width=1, dash='dot'),
                name='Safe Zone (70%)'
            ))
            prob = mrow.get('Failure_Probability_pct', 'N/A')
            rlevel = mrow.get('Risk_Level', 'N/A')
            fig_radar.update_layout(
                title=f"{selected_machine} — Sensor Profile vs Safe Thresholds | Risk: {rlevel} | Failure Prob: {prob}%",
                polar=dict(radialaxis=dict(visible=True, range=[0,100])),
                height=520,
                showlegend=True
            )
            st.plotly_chart(fig_radar, use_container_width=True)
            st.caption("Each axis shows the sensor's current reading as % of its danger threshold. Values >70% (outside safe zone) indicate stress.")

            # Show raw values
            row_display = {c: mrow.get(c, 'N/A') for c in radar_cats}
            row_display['Failure_Probability'] = f"{prob}%"
            row_display['Risk_Level'] = f"{rlevel}"
            st.dataframe(pd.DataFrame([row_display]), use_container_width=True, hide_index=True)
        else:
            st.info("Machine_ID column required for deep-dive view.")

else:
    # AI-driven chart generation for any CSV
    @st.cache_data(show_spinner=False)
    def get_chart_profile(cols_key, sample_key):
        prompt = f"""
Analyse this CSV metadata and return ONLY valid JSON, no markdown.
Columns: {df.columns.tolist()}
First 3 rows: {df.head(3).to_string()}

Return:
{{"charts": [
  {{"title":"...", "type":"bar|line|pie|scatter|histogram", "x":"col", "y":"col_or_null", "color":"col_or_null"}},
  {{"title":"...", "type":"...", "x":"col", "y":"col_or_null", "color":"col_or_null"}},
  {{"title":"...", "type":"...", "x":"col", "y":"col_or_null", "color":"col_or_null"}}
]}}
Use ONLY columns that exist in: {df.columns.tolist()}
"""
        raw = ask_groq_fn(prompt, 600)
        raw = raw.strip().lstrip("```json").lstrip("```").rstrip("```")
        try:
            return json.loads(raw)
        except:
            return {"charts": []}

    with st.spinner("🤖 AI generating charts..."):
        profile = get_chart_profile(str(df.columns.tolist()), df.head(3).to_string())

    charts = profile.get('charts', [])
    if charts:
        tab_labels = [c.get('title', f'Chart {i+1}') for i, c in enumerate(charts)]
        tabs = st.tabs(tab_labels)
        for tab, chart in zip(tabs, charts):
            with tab:
                try:
                    ctype = chart.get('type', 'bar')
                    x_col = chart.get('x')
                    y_col = chart.get('y')
                    c_col = chart.get('color')
                    title = chart.get('title', '')
                    x_ok  = x_col and x_col in df.columns
                    y_ok  = y_col and y_col in df.columns
                    c_ok  = c_col and c_col in df.columns
                    if ctype == 'bar' and x_ok and y_ok:
                        fig = px.bar(df, x=x_col, y=y_col, color=c_col if c_ok else None, title=title)
                    elif ctype == 'line' and x_ok and y_ok:
                        fig = px.line(df, x=x_col, y=y_col, color=c_col if c_ok else None, title=title)
                    elif ctype == 'pie' and x_ok and y_ok:
                        fig = px.pie(df, names=x_col, values=y_col, title=title)
                    elif ctype == 'scatter' and x_ok and y_ok:
                        fig = px.scatter(df, x=x_col, y=y_col, color=c_col if c_ok else None, title=title)
                    elif ctype == 'histogram' and x_ok:
                        fig = px.histogram(df, x=x_col, color=c_col if c_ok else None, title=title)
                    elif x_ok:
                        vc = df[x_col].value_counts().reset_index()
                        vc.columns = [x_col, 'Count']
                        fig = px.bar(vc, x=x_col, y='Count', title=title)
                    else:
                        st.info("Could not render chart.")
                        continue
                    st.plotly_chart(fig, use_container_width=True)
                except Exception as e:
                    st.warning(f"Chart error: {e}")

# ══════════════════════════════════════════════════════════════
# AI Q&A  (16 languages + voice)
# ══════════════════════════════════════════════════════════════
st.markdown(f"### {txt['ai_section']}")

if 'question' not in st.session_state:
    st.session_state.question = ''

# Suggested question buttons
q_cols = st.columns(4)
for i, q in enumerate(txt['suggestions']):
    if q_cols[i].button(q, key=f'sug_{i}'):
        st.session_state.question = q

# Voice input
if SR_AVAILABLE:
    if st.button(txt['voice_btn']):
        r = sr.Recognizer()
        with st.spinner(txt['listening']):
            try:
                with sr.Microphone() as source:
                    r.adjust_for_ambient_noise(source)
                    audio = r.listen(source, timeout=5)
                voice_text = r.recognize_google(audio, language=txt['code'])
                st.session_state.question = voice_text
                st.success(f"{txt['heard']}: {voice_text}")
            except sr.WaitTimeoutError:
                st.error(txt['no_speech'])
            except sr.UnknownValueError:
                st.error(txt['no_speech'])
            except Exception as e:
                st.error(f"Voice error: {e}")
else:
    st.info("🎤 Voice input unavailable — install `speechrecognition` and `pyaudio` to enable.")

question = st.text_input(txt['type_question'], value=st.session_state.question)

if st.button(txt['ask_btn']) and question:
    ctx = st.session_state.get('df_summary', df.head(20).to_string())
    if has_ml:
        high_ctx = df[df['Risk_Level'] == 'HIGH'][
            [c for c in ['Machine_ID','Machine_Type','Temperature_C','Vibration_mms',
                          'Runtime_Hours','Failure_Probability_pct'] if c in df.columns]
        ].head(10).to_string()
        full_ctx = f"Full data summary:\n{ctx}\n\nHIGH risk machines:\n{high_ctx}"
    else:
        full_ctx = f"Data:\n{ctx}"

    prompt_qa = (
        f"You are an expert predictive maintenance engineer.\n"
        f"{full_ctx}\n\n"
        f"Answer in {lang} language with specific machine IDs and actionable advice: {question}"
    )
    with st.chat_message("assistant", avatar="🤖"):
        answer = st.write_stream(ask_groq_stream(prompt_qa, max_tokens=800)())
    if 'history' not in st.session_state:
        st.session_state.history = []
    st.session_state.history.append({'q': question, 'a': answer})

if st.session_state.get('history'):
    with st.expander(txt['history']):
        for item in reversed(st.session_state.history):
            st.write(f"❓ {item['q']}")
            st.write(f"✅ {item['a']}")
            st.divider()

# ══════════════════════════════════════════════════════════════
# EXECUTIVE REPORT
# ══════════════════════════════════════════════════════════════
st.markdown(f"### {txt['report_title']}")

if st.button(txt['report_btn']):
    with st.spinner(txt['generating']):
        if has_ml:
            high_cnt = df[df['Risk_Level'] == 'HIGH']['Machine_ID'].nunique() if 'Machine_ID' in df.columns else len(df[df['Risk_Level'] == 'HIGH'])
            med_cnt  = df[df['Risk_Level'] == 'MEDIUM']['Machine_ID'].nunique() if 'Machine_ID' in df.columns else len(df[df['Risk_Level'] == 'MEDIUM'])
            low_cnt  = total_machines - high_cnt - med_cnt
            top5     = df.nlargest(5, 'Failure_Probability_pct')[
                [c for c in ['Machine_ID','Machine_Type','Failure_Probability_pct'] if c in df.columns]
            ].to_string()
            report_prompt = (
                f"{txt['report_prompt']}\n\n"
                f"Fleet: {total_machines} machines | HIGH: {high_cnt} | MEDIUM: {med_cnt} | LOW: {low_cnt}\n"
                f"Avg health: {avg_health}% | ML Accuracy: {ml_accuracy}%\n"
                f"Top 5 critical machines:\n{top5}\n\n"
                f"Include: Executive Summary, Critical Findings, Immediate Actions (24h), "
                f"Scheduled Maintenance, Cost of Inaction, Conclusion."
            )
        else:
            report_prompt = f"{txt['report_prompt']}\n\nData:\n{df.head(20).to_string()}"

        report = ask_groq_fn(report_prompt, max_tokens=1200)
        st.markdown(report)
        st.download_button(
            "⬇️ Download Report",
            data=report.encode('utf-8'),
            file_name="maintenance_report.txt",
            mime="text/plain"
        )

# ── Footer ────────────────────────────────────────────────────
st.markdown("---")
st.markdown("""
<div style='text-align:center; color:#555; font-size:0.8rem;'>
    ⚙️ AutoAnalyst — AI-Powered Predictive Maintenance | 16 Languages | Voice Input | Random Forest ML<br>
    Built for Industry 4.0 | Powered by Groq LLM + scikit-learn
</div>
""", unsafe_allow_html=True)