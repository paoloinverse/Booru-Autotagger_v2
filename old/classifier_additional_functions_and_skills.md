Additional proposed functions / skills 

# file / folder navigation (GUI local)

- on loading a configured / user selected (via GUI) dataset directory, the application builds a tree view of folders and files that is expandable, collapsible and scrollable. 
- the tree view allows flexible multiselection / deselection of images and/or entire folders / nodes for processing
- each image file brings its own tags view (manually editable, dynamically updated if data is available in memory from the latest current inference data) <- manual edits can be undone by ctrl-z, redone by ctrl-y, edits override dynamic updates and block them unless fully undone. 

# data manipulation
- positive tags promotion: it works differently from the negative, the positive works with a +add button: adds one or more comma separated tags, plus a per-line configurable coefficient to raise the related logits proportionally so that they can be promoted to a higher threshold. The coefficient, of course, can cause the logit to be above 1.0. In order to prevent this, the logits are asymptotically capped past 0.9 so that they will never reach 1.0

# local model storage
- default or user-selectable (GUI) model storage directory passed to the abstraction layer. If a user-selected directory contains previously  independently downloaded models, a smart inspection locates / validates allowed known models. 

# CPU/GPU GUI selection and configuration
- detects and manage extant configuration, detects NVIDIA GPUs, even multiple GPUs, lets the user select which GPUs to use, in which order, same for CPU/RAM. Priority is user-selectable. Evaluate AMD GPU support, but I don't have any so I cannot validate such usage. For smaller models the default is CPU, for huge / giant models and generally big slow models (according to abstraction layer documentation) the suggestion is GPU first. 

# Inference 
- allow user-configurable batch inference if the abstaction layers allows it according to the loaded model or models
- allows selecting, loading and using multiple models (if these fit) across multiple GPUs or GPU(s)/CPU concurrently or serially.
- let the user choose where a model is loaded, suggest reasonable configurations
- if a model also outputs embeddings explicitly, let the user save / export the embedding separately in a json file (user-selectable name or default, per each image filename), one json per image. The json can contain more embeddings, with their widths/dimensions and model, tied to each model offering them. Also works in MCP mode.
- also let the user export the raw unfiltered tags/logits in a separate file, one per image. Caveat: such file will be BIG, hence not a default.
- MCP: receives one image or pointer to image file, and which data to return. Also accepts tags positives promoted and negatives. Returns tags (CSV tags, plus tags list with logits above threshold), can return embeddings as well (with their widths/dimensions and model). 
