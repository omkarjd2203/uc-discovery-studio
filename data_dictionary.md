# Data dictionary

| Table | Grain | Key fields |
| --- | --- | --- |
| Master | One eligible input record | record_id, input_id, original_review, text, analysis_text, scope, source, source_url, feedback_date, rating, classification_method |
| Labels | One supported field value per record and excerpt | record_id, field, label, quote, evidence_type, confidence, reason |
| Research evidence | One question and supporting excerpt per record, or one empty row per unsupported question | record_id, research_question_id, relevance_level, relevant, quote, insight |
| Excluded | One excluded source record | record_id, original_review, exclusion_stage, exclusion_reason, duplicate_group_id, source |
| Audit | One exclusion stage and reason | exclusion_stage, exclusion_reason, records |
| Human validation | One annotation event | record_id, recorded_at, payload |
| Opportunities | One taxonomy or emerging need label | opportunity, supporting_record_ids, evidence_count, score and score components |

**original_review** preserves the source text. **text** is normalized and redacts common email and Indian mobile-number formats. **analysis_text** clips mixed records to identifiable in-scope clauses. **source_metadata** preserves serialized source fields for provenance. **feedback_date** is a posting date. **input_id** is the source workbook's identifier. **record_id** is derived from source identity, or text and provenance where no source ID exists.

**DIRECT** means explicit question evidence. **INDIRECT** means context. **NONE** means classified without supporting evidence. **PENDING** means the selected classifier has not produced a valid result. Confidence is a model or rule assessment. Use the normalized Labels table for multi-label joins and distinct record counts. See taxonomy.json and the Dictionary sheet for supported values.
