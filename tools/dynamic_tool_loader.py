import os
import json
import importlib.util
from agent_framework.tools.tool_registry import ToolRegistry
from agent_framework.nodes import ExecutorNode


def load_tool_schemas_from_folder(schema_folder):
    """Load all tool schemas from a folder of JSON files."""
    schemas = []
    for fname in os.listdir(schema_folder):
        if fname.endswith('.json'):
            with open(os.path.join(schema_folder, fname), 'r') as f:
                schema = json.load(f)
                schemas.append(schema)
    return schemas


def load_tool_function_from_file(py_file, func_name):
    """Dynamically import a function from a Python file."""
    spec = importlib.util.spec_from_file_location(func_name, py_file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return getattr(module, func_name)


def register_dynamic_tools(tool_registry: ToolRegistry, tools_folder: str, schema_folder: str):
    """Register tools by loading schemas and binding to code."""
    schemas = load_tool_schemas_from_folder(schema_folder)
    for schema in schemas:
        tool_name = schema['name']
        py_file = os.path.join(tools_folder, f"{tool_name}.py")
        func = load_tool_function_from_file(py_file, tool_name)
        # Create a dynamic ExecutorNode subclass
        class DynamicToolNode(ExecutorNode):
            def __init__(self):
                super().__init__(
                    node_id=tool_name,
                    inputs=schema['inputs'],
                    outputs=schema['outputs'],
                    tool_name=tool_name,
                    retries=schema.get('retries', 1),
                    timeout=schema.get('timeout', 10.0),
                    memory_limit_mb=schema.get('memory_limit_mb', 50),
                    side_effects=schema.get('side_effects', {}),
                    idempotent=schema.get('idempotent', False)
                )
            def execute(self, **kwargs):
                # Validate inputs using base class
                valid, err = self.validate_inputs(**kwargs)
                if not valid:
                    return {"success": False, "output": {}, "metadata": {"error": err}}
                result = func(**kwargs)
                # Validate outputs
                valid_out, err_out = self.validate_output(result)
                if not valid_out:
                    return {"success": False, "output": {}, "metadata": {"error": err_out}}
                return {"success": True, "output": result, "metadata": {}}
        # Register the tool node instance
        tool_registry.register_tool({
            "name": tool_name,
            "description": schema.get('description', ''),
            "inputs": schema['inputs'],
            "outputs": schema['outputs'],
            "module": py_file
        })
        # Optionally, keep a reference to the node instance for execution
        tool_registry.tool_name_to_id[tool_name] = DynamicToolNode()
