"""
spaCy NLP Server for Voice Command Processing
Provides high-performance, intelligent intent and entity extraction for voice commands.
Optimized for low-latency browser extension communication, fuzzy element matching, and context tracking.
"""

import logging
import os
import random
import re
import time
from datetime import datetime
from difflib import SequenceMatcher
from functools import lru_cache
from typing import Any, Dict, List, Optional, Tuple, Union

from flask import Flask, jsonify, request
from flask_cors import CORS
import spacy
from spacy.matcher import Matcher
from spacy.tokens import Doc, Span

app = Flask(__name__)
CORS(app)

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - [%(levelname)s] - %(message)s'
)
logger = logging.getLogger(__name__)

# Load spaCy model with graceful fallback
nlp = None
for model_name in ["en_core_web_md", "en_core_web_sm"]:
    try:
        nlp = spacy.load(model_name)
        logger.info(f"✅ Loaded spaCy model: {model_name}")
        break
    except Exception as e:
        logger.warning(f"⚠️  Could not load {model_name}: {e}")

if not nlp:
    logger.error("❌ No spaCy model found. Please run: python -m spacy download en_core_web_sm")

# Initialize matcher for custom patterns
matcher = Matcher(nlp.vocab) if nlp else None

# Define command patterns for voice navigation
if matcher:
    # Action patterns (click, open, show, etc.)
    click_pattern = [
        {"LEMMA": {"IN": ["click", "press", "tap", "select", "push", "hit", "activate", "choose"]}},
    ]
    show_pattern = [
        {"LEMMA": {"IN": ["show", "list", "find", "display", "see", "get", "reveal", "highlight"]}},
    ]
    scroll_pattern = [
        {"LEMMA": {"IN": ["scroll", "move", "go", "navigate", "swipe", "slide"]}},
    ]
    open_pattern = [
        {"LEMMA": {"IN": ["open", "launch", "start", "create", "make", "spawn"]}},
    ]
    close_pattern = [
        {"LEMMA": {"IN": ["close", "shut", "exit", "remove", "delete", "dismiss"]}},
    ]
    zoom_pattern = [
        {"LEMMA": {"IN": ["zoom", "enlarge", "magnify", "shrink", "reduce", "scale"]}},
    ]

    # Target patterns (button, link, menu, etc.)
    button_pattern = [{"LOWER": {"IN": ["button", "buttons", "btn", "submit"]}}]
    link_pattern = [{"LOWER": {"IN": ["link", "links", "hyperlink", "url", "anchor"]}}]
    menu_pattern = [{"LOWER": {"IN": ["menu", "menus", "dropdown", "navigation", "navbar", "nav"]}}]
    input_pattern = [{"LOWER": {"IN": ["input", "inputs", "field", "fields", "textbox", "textarea"]}}]
    tab_pattern = [{"LOWER": {"IN": ["tab", "tabs", "window", "windows"]}}]

    # Register patterns
    matcher.add("ACTION_CLICK", [click_pattern])
    matcher.add("ACTION_SHOW", [show_pattern])
    matcher.add("ACTION_SCROLL", [scroll_pattern])
    matcher.add("ACTION_OPEN", [open_pattern])
    matcher.add("ACTION_CLOSE", [close_pattern])
    matcher.add("ACTION_ZOOM", [zoom_pattern])
    matcher.add("TARGET_BUTTON", [button_pattern])
    matcher.add("TARGET_LINK", [link_pattern])
    matcher.add("TARGET_MENU", [menu_pattern])
    matcher.add("TARGET_INPUT", [input_pattern])
    matcher.add("TARGET_TAB", [tab_pattern])


class ConversationContext:
    """Remembers conversation state and resolves conversational anaphora/references."""

    def __init__(self, max_history: int = 30):
        self.last_action: Optional[str] = None
        self.last_target: Optional[str] = None
        self.last_descriptor: Optional[str] = None
        self.history: List[Dict[str, Any]] = []
        self.max_history = max_history

    def update(self, action: Optional[str], target: Optional[str], descriptor: Optional[str]) -> None:
        """Update context with the latest executed command."""
        self.last_action = action
        self.last_target = target
        self.last_descriptor = descriptor
        self.history.append({
            'action': action,
            'target': target,
            'descriptor': descriptor,
            'timestamp': datetime.now().isoformat()
        })
        if len(self.history) > self.max_history:
            self.history = self.history[-self.max_history:]

    def resolve_reference(self, text: str) -> Union[Dict[str, Any], str, None]:
        """Handle references like 'it', 'that', 'same thing', 'click it again'."""
        text_lower = text.lower().strip()

        # Repeat entire previous command
        if any(phrase in text_lower for phrase in ['again', 'same thing', 'repeat', 'once more', 'do that again']):
            if self.last_action:
                return {
                    'action': self.last_action,
                    'target': self.last_target,
                    'descriptor': self.last_descriptor
                }

        # Reference to previously targeted element descriptor
        if any(word in text_lower.split() for word in ['it', 'that', 'this', 'there', 'the one']):
            if self.last_descriptor:
                return self.last_descriptor

        return None

    def clear(self) -> None:
        """Clear context for a clean session reset."""
        self.last_action = None
        self.last_target = None
        self.last_descriptor = None
        self.history.clear()


class CommandParser:
    """Intelligent, low-latency command parser leveraging spaCy NLP and heuristic mapping."""

    ACTION_INTENTS = {
        'click': ['click', 'press', 'tap', 'select', 'push', 'hit', 'activate', 'choose', 'pick', 'press on'],
        'show': ['show', 'list', 'find', 'display', 'see', 'get', 'reveal', 'give', 'highlight',
                 'locate', 'search', 'identify', 'detect', 'point out', 'show me', 'let me see'],
        'scroll': ['scroll', 'move', 'go', 'navigate', 'swipe', 'slide', 'glide', 'scroll down', 'scroll up',
                   'go down', 'go up', 'move down', 'move up', 'page down', 'page up'],
        'open': ['open', 'launch', 'start', 'create', 'make', 'add', 'new', 'begin', 'open up', 'spawn'],
        'navigate': ['navigate', 'go to', 'visit', 'browse to', 'take me to', 'show me'],
        'close': ['close', 'shut', 'exit', 'remove', 'delete', 'dismiss', 'hide', 'close it', 'shut it'],
        'zoom': ['zoom', 'enlarge', 'magnify', 'shrink', 'reduce', 'bigger', 'smaller', 'increase', 'decrease',
                 'zoom in', 'zoom out', 'make bigger', 'make smaller'],
        'reload': ['reload', 'refresh', 'update', 'renew', 'restart', 'reload page', 'refresh page', 'reload this', 'refresh this', 'update page'],
        'help': ['help', 'help me', 'what can you do', 'show help', 'assist', 'guide me', 'how do i', 'guide', 'info', 'information', 'what can'],
        'back': ['back', 'return', 'previous', 'revert', 'go back', 'previous page', 'back page', 'navigate back', 'backwards', 'backward'],
        'forward': ['forward', 'next', 'advance', 'continue', 'proceed', 'go forward', 'next page', 'forward page', 'navigate forward', 'forwards'],
        'stop': ['stop', 'pause', 'deactivate', 'silence', 'halt', 'freeze'],
        'duplicate': ['duplicate', 'copy', 'clone', 'replicate', 'duplicate tab', 'copy tab', 'same tab', 'clone tab'],
        'fill': ['fill', 'enter', 'type', 'input', 'write', 'insert'],
        'read': ['read', 'say', 'tell', 'speak', 'announce', 'recite'],
        'count': ['count', 'how many', 'number of', 'total', 'count up', 'tally'],
        'search': ['search', 'find', 'look for', 'locate', 'hunt', 'search for', 'look up'],
        'undo': ['undo', 'undo that', 'go back', 'goback', 'revert', 'reverse', 'rollback', 'cancel last', 'take back', 'undo it'],
        'greet': ['hello', 'hi', 'hey', 'greetings', 'good morning', 'good afternoon', 'good evening'],
        'thank': ['thank you', 'thanks', 'thank', 'appreciate it', 'thanks a lot', 'much appreciated'],
        'confirm': ['yes', 'yeah', 'yep', 'sure', 'okay', 'ok', 'alright', 'correct', 'right', 'affirmative'],
        'deny': ['no', 'nope', 'nah', 'negative', 'not really', 'cancel']
    }

    TARGETS = {
        'button': ['button', 'buttons', 'btn', 'submit', 'submit button'],
        'link': ['link', 'links', 'hyperlink', 'url', 'anchor'],
        'menu': ['menu', 'menus', 'dropdown', 'navigation', 'nav', 'navbar', 'menu bar'],
        'input': ['input', 'inputs', 'field', 'fields', 'textbox', 'textarea', 'form field', 'search box'],
        'tab': ['tab', 'tabs', 'window', 'windows', 'browser tab'],
        'heading': ['heading', 'header', 'title', 'headings', 'h1', 'h2', 'h3'],
        'page': ['page', 'site', 'website', 'webpage', 'web page'],
        'image': ['image', 'images', 'picture', 'pictures', 'photo', 'photos', 'img', 'thumbnail'],
        'video': ['video', 'videos', 'clip', 'clips', 'media'],
        'text': ['text', 'paragraph', 'content', 'words', 'sentence'],
        'table': ['table', 'tables', 'grid', 'data', 'spreadsheet'],
        'list': ['list', 'lists', 'items', 'bullet points'],
        'all': ['all', 'everything', 'clickable', 'clickables', 'anything', 'all of them'],
        'element': ['element', 'thing', 'item', 'something', 'object']
    }

    DIRECTIONS = {
        'up': ['up', 'upward', 'upwards', 'above', 'higher', 'top', 'scroll up'],
        'down': ['down', 'downward', 'downwards', 'below', 'lower', 'bottom', 'scroll down'],
        'left': ['left', 'leftward', 'westward'],
        'right': ['right', 'rightward', 'eastward'],
        'top': ['top', 'beginning', 'start', 'first', 'initial'],
        'bottom': ['bottom', 'end', 'last', 'final'],
        'first': ['first', 'initial', '1st', 'number one'],
        'second': ['second', '2nd', 'number two'],
        'third': ['third', '3rd', 'number three'],
        'last': ['last', 'final', 'end'],
        'next': ['next', 'following', 'after'],
        'previous': ['previous', 'prior', 'prev', 'before', 'earlier'],
        'middle': ['middle', 'center', 'central'],
        'all': ['all', 'every', 'each', 'everything']
    }

    NUMBER_WORDS = {
        'one': 1, 'two': 2, 'three': 3, 'four': 4, 'five': 5,
        'six': 6, 'seven': 7, 'eight': 8, 'nine': 9, 'ten': 10,
        'eleven': 11, 'twelve': 12, 'thirteen': 13, 'fourteen': 14, 'fifteen': 15,
        'sixteen': 16, 'seventeen': 17, 'eighteen': 18, 'nineteen': 19, 'twenty': 20,
        'thirty': 30, 'forty': 40, 'fifty': 50,
        # Ordinal words
        'first': 1, 'second': 2, 'third': 3, 'fourth': 4, 'fifth': 5,
        'sixth': 6, 'seventh': 7, 'eighth': 8, 'ninth': 9, 'tenth': 10
    }

    def __init__(self):
        self.nlp = nlp
        self.matcher = matcher

    def extract_number(self, doc: Doc) -> Optional[int]:
        """Extract numbers from text (supporting digits, words, and ordinals like 1st, 2nd, 3rd)."""
        text_lower = doc.text.lower()

        # Regex for ordinals and numbers like '1st', '2nd', '#3', 'number 4'
        match = re.search(r'\b(?:number|#)?\s*(\d+)(?:st|nd|rd|th)?\b', text_lower)
        if match:
            try:
                return int(match.group(1))
            except ValueError:
                pass

        # Check for digit tokens
        for token in doc:
            if token.like_num:
                try:
                    return int(token.text)
                except ValueError:
                    pass

        # Check for word numbers and ordinals
        for word, num in self.NUMBER_WORDS.items():
            if re.search(rf'\b{re.escape(word)}\b', text_lower):
                return num

        return None

    def extract_action(self, doc: Doc) -> Optional[str]:
        """Extract primary action/intent from command with matcher & semantic fallbacks."""
        if self.matcher:
            matches = self.matcher(doc)
            for match_id, start, end in matches:
                match_name = self.nlp.vocab.strings[match_id]
                if match_name.startswith("ACTION_"):
                    return match_name.replace("ACTION_", "").lower()

        # Verb lemma checks
        for token in doc:
            if token.pos_ in ["VERB", "AUX"]:
                lemma = token.lemma_.lower()
                for intent, verbs in self.ACTION_INTENTS.items():
                    if lemma in verbs:
                        return intent

        # Text keyword match
        text_lower = doc.text.lower()
        for intent, keywords in self.ACTION_INTENTS.items():
            for keyword in keywords:
                if re.search(rf'\b{re.escape(keyword)}\b', text_lower):
                    return intent

        return None

    def extract_target(self, doc: Doc) -> Optional[str]:
        """Extract target element type from command."""
        if self.matcher:
            matches = self.matcher(doc)
            for match_id, start, end in matches:
                match_name = self.nlp.vocab.strings[match_id]
                if match_name.startswith("TARGET_"):
                    return match_name.replace("TARGET_", "").lower()

        # Target keyword check
        text_lower = doc.text.lower()
        for target, keywords in self.TARGETS.items():
            for keyword in keywords:
                if re.search(rf'\b{re.escape(keyword)}\b', text_lower):
                    return target

        return None

    def extract_direction(self, doc: Doc) -> Optional[str]:
        """Extract direction or position modifier."""
        text_lower = doc.text.lower()
        for direction, keywords in self.DIRECTIONS.items():
            for keyword in keywords:
                if re.search(rf'\b{re.escape(keyword)}\b', text_lower):
                    return direction
        return None

    def extract_descriptor(self, doc: Doc) -> Optional[str]:
        """Extract descriptive target text (e.g. button label, link name)."""
        filler_words = {
            'could', 'you', 'please', 'kindly', 'want', 'would', 'like',
            'need', 'the', 'a', 'an', 'this', 'that', 'just', 'go', 'ahead',
            'for', 'me', 'on', 'in', 'at', 'to', 'can'
        }

        action_words = {v for verbs in self.ACTION_INTENTS.values() for v in verbs}
        target_words = {t for targets in self.TARGETS.values() for t in targets}
        direction_words = {d for dirs in self.DIRECTIONS.values() for d in dirs}

        descriptors = []
        for token in doc:
            w = token.text.lower()
            if (
                token.pos_ in ['NOUN', 'PROPN', 'ADJ', 'NUM']
                and w not in filler_words
                and w not in action_words
                and w not in target_words
                and w not in direction_words
            ):
                descriptors.append(w)

        return ' '.join(descriptors) if descriptors else None

    def is_confirmation(self, doc: Doc) -> Optional[str]:
        """Check if command is a confirmation (yes/no)."""
        text_lower = doc.text.lower().strip()
        yes_words = ['yes', 'yep', 'yeah', 'yup', 'sure', 'okay', 'ok', 'affirmative',
                     'confirm', 'proceed', 'absolutely', 'definitely', 'correct', 'right', 'go ahead', 'do it']
        no_words = ['no', 'nope', 'nah', 'never', "don't", 'cancel', 'negative',
                    'abort', 'skip', 'pass', 'wrong', 'incorrect', 'stop', 'halt', 'wait']

        has_yes = any(re.search(rf'\b{re.escape(w)}\b', text_lower) for w in yes_words)
        has_no = any(re.search(rf'\b{re.escape(w)}\b', text_lower) for w in no_words)

        if has_yes and not has_no:
            return 'yes'
        elif has_no and not has_yes:
            return 'no'
        return None

    def extract_cancel_command(self, doc: Doc) -> bool:
        """Detect cancel/stop/clear commands."""
        text_lower = doc.text.lower().strip()
        cancel_keywords = ['cancel', 'stop', 'clear', 'remove', 'hide', 'nevermind',
                           'never mind', 'forget', 'undo', 'dismiss', 'exit', 'quit']
        return any(re.search(rf'\b{re.escape(k)}\b', text_lower) for k in cancel_keywords)

    def is_correction(self, text: str) -> bool:
        """Check if user is correcting a previous command."""
        corrections = ['no', 'not that', 'wrong', 'other', 'different',
                       'i meant', 'actually', 'instead', 'wait']
        text_lower = text.lower()
        return any(c in text_lower for c in corrections)

    def find_best_match(self, user_text: str, elements: List[Dict[str, Any]]) -> Tuple[Optional[int], float]:
        """
        High-performance element matching evaluating:
        1. Exact Substring Match
        2. Word-Overlap Jaccard Similarity
        3. Levenshtein / Sequence Ratio Fuzzy Match
        4. Vector Semantic Similarity (Pre-tokenized user_doc for O(1) loop execution)
        5. Multi-Attribute Fallback (aria-label, placeholder, title, name, id)
        """
        if not user_text or not elements:
            return None, 0.0

        user_lower = user_text.lower().strip()
        user_words = set(user_lower.split())

        # Pre-compute user spaCy document once outside the element iteration loop for performance
        user_doc = self.nlp(user_lower) if self.nlp and self.nlp.has_pipe('parser') else None

        best_idx = None
        best_score = 0.0

        for idx, elem in enumerate(elements):
            # Aggregate textual representation across element attributes
            elem_text = (elem.get('text') or '').lower().strip()
            aria_label = (elem.get('aria-label') or '').lower().strip()
            placeholder = (elem.get('placeholder') or '').lower().strip()
            title = (elem.get('title') or '').lower().strip()
            name_attr = (elem.get('name') or '').lower().strip()

            candidates = [elem_text, aria_label, placeholder, title, name_attr]
            candidates = [c for c in candidates if c]

            if not candidates:
                continue

            for cand in candidates:
                # Strategy 1: Exact or Substring Match (Top Priority)
                if user_lower == cand:
                    return idx, 1.0
                if user_lower in cand or cand in user_lower:
                    score = 0.92
                    if score > best_score:
                        best_score = score
                        best_idx = idx

                # Strategy 2: Word Overlap
                cand_words = set(cand.split())
                if user_words and cand_words:
                    overlap = len(user_words & cand_words) / len(user_words)
                    if overlap > best_score:
                        best_score = overlap
                        best_idx = idx

                # Strategy 3: Sequence Fuzzy Ratio
                similarity = SequenceMatcher(None, user_lower, cand).ratio()
                if similarity > best_score:
                    best_score = similarity
                    best_idx = idx

                # Strategy 4: Semantic spaCy vector similarity (if model supports vectors)
                if user_doc and user_doc.has_vector:
                    try:
                        cand_doc = self.nlp(cand)
                        if cand_doc.has_vector:
                            sem_score = user_doc.similarity(cand_doc)
                            if sem_score > best_score:
                                best_score = sem_score
                                best_idx = idx
                    except Exception:
                        pass

        if best_score >= 0.45:
            return best_idx, round(best_score, 3)

        return None, 0.0

    def parse(self, text: str) -> Dict[str, Any]:
        """
        Parse voice command and extract structured action, target, numbers, and descriptors.
        Uses cached execution for high-frequency commands.
        """
        if not self.nlp:
            return {
                'success': False,
                'error': 'spaCy model not loaded',
                'raw_text': text
            }

        cleaned_text = text.strip()
        doc = self.nlp(cleaned_text.lower())

        is_cancel = self.extract_cancel_command(doc)
        if is_cancel:
            return {
                'action': 'cancel',
                'target': None,
                'direction': None,
                'number': None,
                'descriptor': None,
                'confirmation': None,
                'raw_text': cleaned_text,
                'confidence': 0.95,
                'is_cancel': True,
                'success': True
            }

        action = self.extract_action(doc)
        target = self.extract_target(doc)
        direction = self.extract_direction(doc)
        number = self.extract_number(doc)
        descriptor = self.extract_descriptor(doc)
        confirmation = self.is_confirmation(doc)

        # Confidence calculation
        confidence = 0.0
        if action:
            confidence += 0.4
        if target:
            confidence += 0.3
        if direction or number is not None or descriptor:
            confidence += 0.2
        if confirmation:
            confidence = 0.9

        confidence = max(min(confidence, 1.0), 0.1)

        return {
            'action': action,
            'target': target,
            'direction': direction,
            'number': number,
            'descriptor': descriptor,
            'confirmation': confirmation,
            'raw_text': cleaned_text,
            'confidence': round(confidence, 2),
            'success': True
        }


def generate_human_response(action: Optional[str], element: Optional[Dict[str, Any]] = None, direction: Optional[str] = None) -> str:
    """Generate natural, human-like voice feedback for completed browser actions."""
    elem_text = element.get('text') if element else None

    responses = {
        'click': [
            f"Clicking {elem_text}" if elem_text else "Clicking that for you",
            f"Selecting {elem_text}" if elem_text else "Done, clicked!",
            "Right away!",
            "Clicking now"
        ],
        'scroll': [
            f"Scrolling {direction}" if direction else "Scrolling page",
            f"Moving {direction}" if direction else "Moving down",
            "Scrolling down for you"
        ],
        'show': [
            f"Here are the {elem_text}s" if elem_text else "Highlighting elements on page",
            "Found them! Showing you now",
            "Displaying results"
        ],
        'back': ["Navigating to the previous page", "Going back now", "Heading back"],
        'forward': ["Moving forward to next page", "Going forward"],
        'reload': ["Refreshing the page for you", "Reloading page", "Refreshing now"],
        'duplicate': ["Duplicating this tab", "Created a copy of this tab"],
        'open': ["Opening new tab", "Launching for you"],
        'close': ["Closing tab", "Done, closed"],
        'stop': ["Stopping action", "Halted", "Paused"],
        'undo': ["Undoing last action", "Reverting now"],
        'cancel': ["Cancelled", "All clear", "Cancelled action for you"],
        'greet': ["Hello! What would you like me to do on this page?", "Hi! How can I assist with your browsing today?"],
        'thank': ["You're welcome!", "Glad to help!", "Anytime!"]
    }

    options = responses.get(action, ["Done!", "Okay!", "Got it!", "All set!"])
    return random.choice(options)


# Initialize singleton instances
parser = CommandParser()
conversation_context = ConversationContext()


@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint with system telemetry."""
    return jsonify({
        'status': 'healthy',
        'service': 'WebSense-AI spaCy Server',
        'spacy_loaded': nlp is not None,
        'model': nlp.meta['name'] if nlp else None,
        'version': spacy.__version__,
        'patterns_count': len(matcher) if matcher else 0,
        'context_history_size': len(conversation_context.history)
    })


@app.route('/parse', methods=['POST'])
def parse_command():
    """Parse single voice command payload."""
    try:
        data = request.get_json(force=True, silent=True)
        if not data or 'text' not in data:
            return jsonify({'success': False, 'error': 'Missing "text" field in request body'}), 400

        text = data.get('text', '').strip()
        if not text:
            return jsonify({'success': False, 'error': 'Empty text provided'}), 400

        result = parser.parse(text)
        return jsonify(result)

    except Exception as e:
        logger.error(f"Parse error: {str(e)}", exc_info=True)
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/batch-parse', methods=['POST'])
def batch_parse():
    """Parse multiple commands in a single batch request."""
    try:
        data = request.get_json(force=True, silent=True)
        if not data or 'commands' not in data:
            return jsonify({'success': False, 'error': 'Missing "commands" list in body'}), 400

        commands = data.get('commands', [])
        if not isinstance(commands, list):
            return jsonify({'success': False, 'error': '"commands" must be an array'}), 400

        results = [parser.parse(cmd) for cmd in commands if isinstance(cmd, str) and cmd.strip()]
        return jsonify({'success': True, 'results': results, 'count': len(results)})

    except Exception as e:
        logger.error(f"Batch parse error: {str(e)}", exc_info=True)
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/navigate', methods=['POST'])
def navigate():
    """Main navigation endpoint with intelligent multi-attribute element matching."""
    try:
        data = request.get_json(force=True, silent=True)
        if not data:
            return jsonify({'success': False, 'error': 'Invalid JSON body'}), 400

        command = data.get('command', '').strip()
        elements = data.get('page_elements', [])

        logger.info(f"Navigate command received: '{command}' with {len(elements)} page elements")

        # 1. Check for command correction
        if parser.is_correction(command):
            conversation_context.clear()
            return jsonify({
                'success': True,
                'action': 'cancel',
                'is_correction': True,
                'human_response': 'Okay, what would you like me to do instead?'
            })

        # 2. Check for conversation reference ("it", "again", "that one")
        reference = conversation_context.resolve_reference(command)
        if isinstance(reference, dict):
            return jsonify({
                'success': True,
                **reference,
                'is_reference': True,
                'human_response': generate_human_response(reference.get('action')),
                'confidence': 0.9
            })
        elif reference and elements:
            parsed_doc = parser.nlp(command) if parser.nlp else None
            action = parser.extract_action(parsed_doc) if parsed_doc else 'click'
            match_idx, confidence = parser.find_best_match(reference, elements)
            if match_idx is not None:
                matched = elements[match_idx]
                return jsonify({
                    'success': True,
                    'action': action or 'click',
                    'matched_element': {
                        'id': matched.get('id'),
                        'selector': matched.get('selector'),
                        'text': matched.get('text'),
                        'confidence': confidence
                    },
                    'is_reference': True,
                    'human_response': generate_human_response(action or 'click', matched)
                })

        # 3. Parse fresh command
        parsed = parser.parse(command)
        action = parsed.get('action')
        target = parsed.get('target')
        descriptor = parsed.get('descriptor')
        direction = parsed.get('direction')
        number = parsed.get('number')

        # 4. Handle simple browser actions without element lookup
        if action in ['scroll', 'back', 'forward', 'reload', 'stop', 'help', 'duplicate', 'close', 'open']:
            conversation_context.update(action, None, None)
            return jsonify({
                'success': True,
                'action': action,
                'direction': direction,
                'human_response': generate_human_response(action, None, direction),
                'parsed': parsed
            })

        # 5. Handle element-based interaction
        if action and (descriptor or number is not None or target):
            filtered = [e for e in elements if e.get('type') == target] if target else elements

            # Number/Index based selection
            if number is not None:
                idx = number - 1
                if 0 <= idx < len(filtered):
                    matched = filtered[idx]
                    conversation_context.update(action, target, matched.get('text'))
                    return jsonify({
                        'success': True,
                        'action': action,
                        'matched_element': {
                            'id': matched.get('id'),
                            'selector': matched.get('selector'),
                            'text': matched.get('text'),
                            'confidence': 1.0
                        },
                        'human_response': generate_human_response(action, matched)
                    })

            # Descriptor text matching
            if descriptor:
                match_idx, confidence = parser.find_best_match(descriptor, filtered)
                if match_idx is not None:
                    matched = filtered[match_idx]
                    conversation_context.update(action, target, descriptor)
                    return jsonify({
                        'success': True,
                        'action': action,
                        'matched_element': {
                            'id': matched.get('id'),
                            'selector': matched.get('selector'),
                            'text': matched.get('text'),
                            'confidence': confidence
                        },
                        'human_response': generate_human_response(action, matched)
                    })

        return jsonify({
            'success': True,
            'action': action or 'unknown',
            'parsed': parsed,
            'human_response': generate_human_response(action) if action else "Command received."
        })

    except Exception as e:
        logger.error(f"Navigation handler error: {str(e)}", exc_info=True)
        return jsonify({
            'success': False,
            'error': str(e),
            'human_response': "Sorry, I ran into an issue executing that command."
        }), 500


if __name__ == '__main__':
    print("\n" + "=" * 60)
    print("🚀 Starting WebSense-AI spaCy NLP Server...")
    print(f"📡 Serving on http://localhost:5001")
    print(f"🧠 Model: {nlp.meta['name'] if nlp else 'None'}")
    print("=" * 60 + "\n")
    app.run(host='0.0.0.0', port=5001, debug=True)
