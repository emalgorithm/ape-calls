"""Rows of the table of calls shared across species (paper Table 1): one context of use per row, one call per species.

clade is [chimp, bonobo, gorilla, orang]: True if the species has a call in that row.
"""

ROWS: list[dict] = [
    {
        "id": "social-play",
        "context": "Social play",
        "acoustics": "Repeated short, breathy, often noisy elements",
        "clade": [True, True, True, True],
        "cells": {
            "Chimpanzee": {"call_name": "Laughter", "dagger": False},
            "Bonobo": {"call_name": "Pant Laugh", "dagger": False},
            "Gorilla": {"call_name": "Chuckle", "dagger": False},
            "Orangutan": {"call_name": "Ahh Vocalisation", "dagger": False},
        },
    },
    {
        "id": "escalated-distress",
        "context": "Escalated juvenile distress",
        "acoustics": "Very high-pitched calls in repeated bouts",
        "clade": [True, True, True, True],
        "cells": {
            "Chimpanzee": {"call_name": "Tantrum Scream", "dagger": False},
            "Bonobo": {"call_name": "Infant Scream", "dagger": False},
            "Gorilla": {"call_name": "Cry", "dagger": False},
            "Orangutan": {"call_name": "Crying And Screaming", "dagger": False},
        },
    },
    {
        "id": "acute-distress",
        "context": "Acute distress or attack",
        "acoustics": "Loud, high-pitched, high-intensity calls",
        "clade": [True, True, True, True],
        "cells": {
            "Chimpanzee": {"call_name": "Sos Scream", "dagger": False},
            "Bonobo": {"call_name": "Scream", "dagger": True},
            "Gorilla": {"call_name": "Scream", "dagger": True},
            "Orangutan": {"call_name": "Bared-Teeth Scream", "dagger": False},
        },
    },
    {
        "id": "infant-distress",
        "context": "Infant or juvenile distress",
        "acoustics": "Soft, tonal calls of rising and falling pitch",
        "clade": [True, True, True, True],
        "cells": {
            "Chimpanzee": {"call_name": "Whimper", "dagger": False},
            "Bonobo": {"call_name": "Pout Moan", "dagger": False},
            "Gorilla": {"call_name": "Whimper", "dagger": False},
            "Orangutan": {"call_name": "Soft Hoot/Whimper", "dagger": False},
        },
    },
    {
        "id": "copulation",
        "context": "Copulation",
        "acoustics": "High-pitched calls in rhythmic series",
        "clade": [True, True, False, True],
        "cells": {
            "Chimpanzee": {"call_name": "Copulation Scream", "dagger": False},
            "Bonobo": {"call_name": "Scream", "dagger": True},
            "Gorilla": None,  # gorillas give no scream at copulation, only the pulsed grunts of copulation-alt (R. Salmi)
            "Orangutan": {"call_name": "Mating Squeals", "dagger": False},
        },
    },
    {
        "id": "long-distance",
        "context": "Long-distance calling",
        "acoustics": "Loud, far-carrying series of tonal hoots that build in intensity",
        "clade": [True, True, True, True],
        "cells": {
            "Chimpanzee": {"call_name": "Build Up", "dagger": False},
            "Bonobo": {"call_name": "High Hoot", "dagger": True},
            "Gorilla": {"call_name": "Hoot Series", "dagger": False},
            "Orangutan": {"call_name": "Long Call", "dagger": False},
        },
    },
    {
        "id": "alarm-threat",
        "context": "Alarm or threat",
        "acoustics": "Loud, short, harsh calls with abrupt onsets, singly or in short bouts",
        "clade": [True, True, True, True],
        "cells": {
            "Chimpanzee": {"call_name": "Bark", "dagger": False},
            "Bonobo": {"call_name": "High Hoot", "dagger": True},
            "Gorilla": {"call_name": "Bark", "dagger": False},
            "Orangutan": {"call_name": "Bark", "dagger": False},
        },
    },
    {
        "id": "food",
        "context": "Food and foraging",
        "acoustics": "Soft, low-pitched, brief noisy calls",
        "clade": [True, True, True, False],
        "cells": {
            "Chimpanzee": {"call_name": "Food Grunt", "dagger": False},
            "Bonobo": {"call_name": "Grunt", "dagger": False},
            "Gorilla": {"call_name": "Double Grunt", "dagger": True},
            "Orangutan": None,
        },
    },
    {
        "id": "copulation-alt",
        "context": "Copulation (alternative)",
        "acoustics": "Soft, low-frequency, rapidly repeated noisy pulses in long bouts",
        "clade": [True, False, True, True],
        "cells": {
            "Chimpanzee": {"call_name": "Copulation Pant", "dagger": False},
            "Bonobo": None,
            "Gorilla": {"call_name": "Copulation Grunt", "dagger": False},
            "Orangutan": {"call_name": "Grumble", "dagger": True},
        },
    },
]
