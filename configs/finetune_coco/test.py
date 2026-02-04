from mmyolo.registry import MODELS

# Check if registered
print('YOLOv9Backbone in registry:', 'YOLOv9Backbone' in MODELS.module_dict) 

# List all registered models
print('All registered models:', list(MODELS.module_dict.keys()))