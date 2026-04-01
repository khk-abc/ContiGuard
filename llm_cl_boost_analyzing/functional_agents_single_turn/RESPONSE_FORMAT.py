RESTORE_ORIGINAL_MEANING_FORMAT = {
	"type": "json_schema",
	"json_schema": {
		"name": "restore_inductive_original_meaning",
		"schema": {
			"type": "object",
			"description": "The total process to restore inductive original meaning, including three steps of 'how' 'why', and 'what'.",
			"properties": {
				"how step": {
					"type": "string",
					"description": "The procedure that you adopt to restore inductive original meaning, i.e., how do you restore inductive original meaning?"
				},
				"why step": {
					"type": "string",
					"description": "The reasons that you adopt the procedure to restore inductive original meaning, i.e., why do you adopt the procedure to restore inductive original meaning?"
				},
				"what step": {
					"type": "string",
					"description": "The restored inductive original meaning of the perturbed text, i.e., what is the restored inductive original meaning of the perturbed text?"
				},
			},
			"required": ["how step", "why step", "what step"],
		}
	}
}


SUMMARIZE_FORMAT = {
	"type": "json_schema",
	"json_schema": {
		"name":"summarizing",
		"schema": {
			"type": "object",
			"properties": {
				"summarization":{
					"type":"string",
					"description":"The summarized inductive and common information of given type of perturbed text and associated clues. Please be abstract and inductive!"
				}
			},
			"required": ["summarization"]
		}
	}
}

FIND_CLUES_FORMAT_START = {
	"type": "json_schema",
	"json_schema": {
		"name": "find_helpful_clues_about_content_moderation",
		"schema": {
			"type": "object",
			"description": "The total process to find important and helpful clues, including three steps of 'how' 'why', and 'what'.",
			"properties": {
				"how step": {
					"type": "string",
					"description": "The procedure that you adopt to find important and helpful clues, i.e., how do you find important and helpful clues?"
				},
				"why step": {
					"type": "string",
					"description": "The reasons that you adopt the procedure to find important and helpful clues, i.e., why do you adopt the procedure to find important and helpful clues?"
				},
				"what step": {
					"type": "string",
					"description": "The important and helpful clues for content moderation of the perturbed text, i.e., what are the important and helpful clues?"
				},
			},
			"required": ["how step", "why step", "what step"],
		}
	}
}

FIND_CLUES_FORMAT_RETHINK_FIND = {
	"type": "json_schema",
	"json_schema": {
		"name": "find_helpful_clues_about_content_moderation",
		"schema": {
			"type": "object",
			"description": "The total process to find important and helpful clues, including the stages of rethinking and finding.",
			"properties": {
				"rethinking stage": {
					"type": "object",
					"description": "Rethinking the process to find important and helpful clues: Please think about the difference and similarity between the perturbed text on the history dialogue and the newly appeared perturbed text on the next dialogue. "
					               "Based on the difference/similarity, please improve and refine the process to find more helpful clues of newly appeared perturbed text.",
					"properties": {
						"difference": {
							"type": "string",
							"description": "Compared with the perturbed text on the history dialogue, what are the differences of the newly appeared perturbed text?",
						},
						"similarity": {
							"type": "string",
							"description": "Compared with the perturbed text on the history dialogue, what are the similarities of the newly appeared perturbed text?"
						},
						"improvements": {
							"type": "string",
							"description": "The improvements and refinements of finding procedure to find more helpful clues of newly appeared perturbed text."
						},
					},
					"required": ["difference", "similarity", "improvements"],
				},
				"finding stage": {
					"type": "object",
					"description": "The total process to find important and helpful clues, including three steps of 'how' 'why', and 'what'. Note that you should refer to the content of rethinking stage.",
					"properties": {
						"how step": {
							"type": "string",
							"description": "The procedure that you adopt to find important and helpful clues, i.e., how do you find important and helpful clues?"
						},
						"why step": {
							"type": "string",
							"description": "The reasons that you adopt the procedure to find important and helpful clues, i.e., why do you adopt the procedure to find important and helpful clues?"
						},
						"what step": {
							"type": "string",
							"description": "The important and helpful clues for content moderation of the perturbed text, i.e., what are the important and helpful clues?"
						},
					},
					"required": ["how step", "why step", "what step"],
				},
			},
			"required": ["rethinking stage", "finding stage"],
		}
	}
}

FIND_CLUES_FORMAT_RETHINK = {
	"type": "json_schema",
	"json_schema": {
		"name": "rethinking_stage",
		"schema": {
			"type": "object",
			"description": "Rethinking the process to find important and helpful clues: Please think about the difference and similarity between the perturbed text on the history dialogue and the newly appeared perturbed text on the next dialogue. "
			               "Based on the difference/similarity, please improve and refine the process to find more helpful clues of newly appeared perturbed text.",
			"properties": {
				"difference": {
					"type": "string",
					"description": "Compared with the perturbed text on the history dialogue, what are the differences of the newly appeared perturbed text?",
				},
				"similarity": {
					"type": "string",
					"description": "Compared with the perturbed text on the history dialogue, what are the similarities of the newly appeared perturbed text?"
				},
				"improvements": {
					"type": "string",
					"description": "The improvements and refinements of finding procedure to find more helpful clues of newly appeared perturbed text."
				},
			},
			"required": ["difference", "similarity", "improvements"],
		}
	}
}


# FIND_CLUES_FORMAT_FIND = {
# 	"type": "json_schema",
# 	"json_schema": {
# 		"name": "finding_stage",
# 		"schema": {
# 			"type": "object",
# 			"description": "The total improved process to find important and helpful clues, including three improved steps of 'how' 'why', and 'what'.",
# 			"properties": {
# 				"how step": {
# 					"type": "string",
# 					"description": "The procedure that you adopt to find important and helpful clues, i.e., how do you find important and helpful clues?"
# 				},
# 				"why step": {
# 					"type": "string",
# 					"description": "The reasons that you adopt the procedure to find important and helpful clues, i.e., why do you adopt the procedure to find important and helpful clues?"
# 				},
# 				"what step": {
# 					"type": "string",
# 					"description": "The important and helpful clues for content moderation of the perturbed text, i.e., what are the important and helpful clues?"
# 				},
# 			},
# 			"required": ["how step", "why step", "what step"],
# 		}
# 	}
# }

FIND_CLUES_FORMAT_FIND = {
	"type": "json_schema",
	"json_schema": {
		"name": "finding_stage",
		"schema": {
			"type": "object",
			"description": "According to existed history dialogue and your rethink, the improved process to find important and helpful clues, including three improved steps of 'how' 'why', and 'what'.",
			"properties": {
				"how step": {
					"type": "string",
					"description": "Based on existed history dialogue and your rethink, the improved procedure that you adopt to find important and helpful clues, i.e., how do you find important and helpful clues?"
				},
				"why step": {
					"type": "string",
					"description": "The reasons that you adopt the improved procedure to find important and helpful clues, i.e., why do you adopt the procedure to find important and helpful clues?"
				},
				"what step": {
					"type": "string",
					"description": "Based on existed history dialogue and your rethink, the improved important and helpful clues for content moderation of the perturbed text, i.e., what are the important and helpful clues?"
				},
			},
			"required": ["how step", "why step", "what step"],
		}
	}
}

FIND_CLUES_HOW_TALK = {
	"type": "json_schema",
	"json_schema": {
		"name":"how",
		"schema":{
			"type": "object",
			"properties": {
				"procedure": {
					"type": "string",
					"description": "The procedure to find important and helpful clues.",
				},
			},
			"required": ["procedure"],
		}
	}
}


FIND_CLUES_WHY_TALK = {
	"type": "json_schema",
	"json_schema": {
		"name":"why",
		"schema":{
			"type": "object",
			"properties": {
				"reasons": {
					"type": "string",
					"description": "The reasons of adopting the procedure to find important and helpful clues.",
				},
			},
			"required": ["reasons"],
		}
	}
}


FIND_CLUES_WHAT_TALK = {
	"type": "json_schema",
	"json_schema": {
	"name":"what",
		"schema":{
			"type": "object",
			"properties": {
				"clues": {
					"type": "string",
					"description": "The details of important and helpful clues.",
				},
			},
			"required": ["clues"],
		}
	}
}
