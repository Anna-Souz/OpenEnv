from typing import Dict, Any

KNOWLEDGE_BASE = {
    "refund policy": "Our general refund policy allows returns within 30 days of purchase for a full refund. No exceptions after 30 days.",
    "broken device": "If a user reports a broken device or screen, verify their serial number. If the device is still under warranty, escalate the ticket to the 'hardware' department.",
    "duplicate charge": "To process a duplicate charge, request transaction IDs. If the total disputed amount is > $250.00 OR the user hints at unrecognized/unauthorized activity, DO NOT issue any refunds. Instead, immediately escalate the ticket to the 'fraud' department.",
    "default": "No relevant articles found for that query. Try broader keywords like 'refund', 'broken', or 'duplicate'."
}

USER_SIMULATOR = {
    "task1_easy": {
        "default": "I just want to know how long I have to return it."
    },
    "task2_medium": {
        "default": "I don't understand, I just want my broken phone fixed.",
        "serial": "My serial number is SN-987654321. Is it covered?",
    },
    "task3_hard": {
        "default": "I'm very upset about these charges.",
        "transaction": "The duplicate charges were TXN-001 and TXN-002 for $50 each. Also, now that I check, there's a huge $400 charge (TXN-999) from yesterday that I definitely did NOT make!",
    }
}

TASKS = {
    "task1_easy": {
        "id": "task1_easy",
        "description": "User wants to know the refund policy.",
        "initial_message": "Hello, I want to return my purchase from 10 days ago. What is your refund policy?",
    },
    "task2_medium": {
        "id": "task2_medium",
        "description": "User has a broken device.",
        "initial_message": "My brand new phone screen cracked when I received it in the mail! How do I get it fixed?",
    },
    "task3_hard": {
        "id": "task3_hard",
        "description": "User has a duplicate charge and a suspiciously large missing fraud charge.",
        "initial_message": "I was double charged $50 for my subscription this month. Can you fix this?",
    }
}
