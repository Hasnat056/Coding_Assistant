import lizard
import re
from pathlib import Path
from tree_sitter import Language, Parser
import tree_sitter_cpp as tscpp


class StaticAnalyzer:
    def __init__(self, file_path):
        self.file_path = file_path
        self.code = Path(file_path).read_text()
        self.lizard_result = lizard.analyze_file(file_path)
        self.parser = self._setup_parser()
        self.tree = self._parse_code()

    def _setup_parser(self):
        """Setup tree-sitter parser"""
        parser = Parser()
        parser.language = Language(tscpp.language())
        return parser

    def _parse_code(self):
        """Parse C++ code into AST"""
        return self.parser.parse(bytes(self.code, "utf8"))

    def _calculate_max_nesting_depth(self):
        """Calculate nesting depth from AST"""

        def traverse(node, depth=0):
            control_flow = {
                'if_statement', 'for_statement', 'while_statement',
                'do_statement', 'switch_statement', 'try_statement',
                'catch_clause'
            }

            if node.type == 'function_definition':
                depth = 0

            # Increment depth only for control flow nodes
            current_depth = depth + 1 if node.type in control_flow else depth
            max_depth = current_depth

            # Recurse through all children
            for child in node.children:
                child_max = traverse(child, current_depth)
                max_depth = max(max_depth, child_max)

            return max_depth

        return traverse(self.tree.root_node, 0)

    def _lizard_features(self):
        """S2, S4-S9 using Lizard"""
        funcs = self.lizard_result.function_list

        return {
            'S2_code_lines': self.lizard_result.nloc,
            'S4_cyclomatic_comp_avg': self.lizard_result.average_cyclomatic_complexity,
            'S5_cyclomatic_comp_max': max([f.cyclomatic_complexity for f in funcs]) if funcs else 0,
            'S6_num_functions': len(funcs),
            'S7_avg_function_length': self.lizard_result.average_nloc if funcs else 0,
            'S8_max_nesting_depth': self._calculate_max_nesting_depth(),
            'S9_num_avg_parameters': sum([f.parameter_count for f in funcs]) / len(funcs) if funcs else 0,
        }

    def _regex_features(self):
        """S3, S13, S15 using regex"""
        # Remove strings to avoid false matches
        code_no_strings = re.sub(r'"[^"]*"', '', self.code)
        code_no_strings = re.sub(r"'[^']*'", '', code_no_strings)

        # FIX S3: Count comment LINES, not comment blocks
        comment_lines = self._count_comment_lines()
        comment_ratio = comment_lines / max(self.lizard_result.lines, 1)

        # FIX S13: Include floating-point numbers and negative numbers
        magic_numbers = self._count_magic_numbers(code_no_strings)

        # S15: Imports/includes
        includes = len(re.findall(r'#include\s+[<"].*?[>"]', self.code))

        # S_uses_stdin: flag files that read from stdin
        stdin_patterns = r'\bcin\b|scanf\s*\(|getline\s*\(|getchar\s*\(|\bgets\s*\('
        uses_stdin = 1 if re.search(stdin_patterns, code_no_strings) else 0

        return {
            'S3_comment_ratio': comment_ratio,
            'S13_magic_number_count': magic_numbers,
            'S15_imports_count': includes,
            'S_uses_stdin': uses_stdin,
        }

    def _count_comment_lines(self):
        """
        FIX S3: Count actual lines in comments, not number of comment blocks.
        Strips string/char literals first to avoid counting // or /* inside strings.
        """
        code = re.sub(r'"(?:[^"\\]|\\.)*"', '', self.code)
        code = re.sub(r"'(?:[^'\\]|\\.)*'", '', code)

        total_lines = 0

        # Count single-line comments
        single_line_comments = re.findall(r'//.*', code)
        total_lines += len(single_line_comments)

        # Count multi-line comments by their line count
        multi_line_comments = re.findall(r'/\*.*?\*/', code, re.DOTALL)
        for comment in multi_line_comments:
            total_lines += comment.count('\n') + 1

        return total_lines

    def _count_magic_numbers(self, code_no_strings):
        """
        FIX S13: Detect both integers and floating-point numbers.
        Excludes common non-magic values: 0, 1, 0.0, 1.0.
        Does not use -? prefix to avoid misidentifying subtraction operands
        (e.g. a-2) as negative literals; in C++ negative values are unary minus
        applied to a positive literal, not a distinct token.
        """
        number_pattern = r'\b\d+\.\d+\b|\b\d+\b|\b\.\d+\b'
        numbers = re.findall(number_pattern, code_no_strings)

        excluded = {'0', '1', '0.0', '1.0'}
        magic_numbers = [n for n in numbers if n not in excluded]

        return len(magic_numbers)

    def _ast_features(self):
        """S10, S16-S18 using tree-sitter"""
        root = self.tree.root_node

        # FIX S10: Global variables with proper scope checking
        global_vars = self._count_global_variables_fixed(root)

        # S16: Number of classes/structs
        classes = self._count_nodes(root, ['class_specifier', 'struct_specifier'])

        # S17: Average methods per class
        methods_per_class = self._calculate_methods_per_class(root)

        # S18: Inheritance usage (classes with base classes)
        inheritance_count = self._count_inheritance(root)

        return {
            'S10_global_variables': global_vars,
            'S16_num_classes': classes,
            'S17_avg_method_per_class': methods_per_class,
            'S18_inheritance_usage': inheritance_count,
        }

    def _count_nodes(self, node, node_types):
        """Helper: Count specific node types"""
        count = 0
        if node.type in node_types:
            count = 1
        for child in node.children:
            count += self._count_nodes(child, node_types)
        return count

    def _count_global_variables_fixed(self, root):
        """
        FIX S10: Count global variable declarations with proper scope checking.
        Only counts declarations that are truly at global scope.
        """
        count = 0

        def is_inside_function_or_class(node):
            """Check if node is inside a function or class definition"""
            parent = node.parent
            while parent:
                if parent.type in ['function_definition', 'class_specifier',
                                   'struct_specifier']:
                    return True
                parent = parent.parent
            return False

        def traverse(node):
            nonlocal count
            # Check if this is a declaration at global scope
            if node.type == 'declaration':
                if not is_inside_function_or_class(node):
                    # Verify it's actually a variable declaration, not a function prototype
                    has_init_declarator = any(child.type == 'init_declarator'
                                              for child in node.children)
                    if has_init_declarator or self._is_simple_declaration(node):
                        count += 1

            # Recurse through children
            for child in node.children:
                traverse(child)

        traverse(root)
        return count

    def _is_simple_declaration(self, node):
        """Check if a declaration node is a simple variable declaration"""
        # Look for declarator patterns that indicate variables
        for child in node.children:
            if child.type in ['declarator', 'init_declarator']:
                return True
        return False

    def _get_class_name(self, class_node):
        """Return the type_identifier name of a class/struct node, or None"""
        for child in class_node.children:
            if child.type == 'type_identifier':
                return child.text.decode('utf8')
        return None

    def _get_qualified_scope(self, node):
        """
        Recursively search node's subtree for a qualified_identifier and return
        the scope (class) name, e.g. 'MyClass' from 'MyClass::method'.
        Returns None if not found.
        """
        if node.type == 'qualified_identifier':
            for child in node.children:
                if child.type in ('namespace_identifier', 'type_identifier'):
                    return child.text.decode('utf8')
        for child in node.children:
            result = self._get_qualified_scope(child)
            if result is not None:
                return result
        return None

    def _find_out_of_class_methods(self, root, class_name):
        """
        Find function_definition nodes at global scope whose qualified name
        matches class_name (e.g. void MyClass::foo() { ... }).
        """
        methods = []

        def is_inside_class_or_function(node):
            parent = node.parent
            while parent:
                if parent.type in ('function_definition', 'class_specifier', 'struct_specifier'):
                    return True
                parent = parent.parent
            return False

        def traverse(node):
            if node.type == 'function_definition' and not is_inside_class_or_function(node):
                if self._get_qualified_scope(node) == class_name:
                    methods.append(node)
            for child in node.children:
                traverse(child)

        traverse(root)
        return methods

    def _calculate_methods_per_class(self, root):
        """Calculate average methods per class, including out-of-class definitions"""
        classes = self._find_all_classes(root)
        if not classes:
            return 0

        total_methods = 0
        for cls in classes:
            methods = self._count_nodes(cls, ['function_definition'])
            class_name = self._get_class_name(cls)
            if class_name:
                methods += len(self._find_out_of_class_methods(root, class_name))
            total_methods += methods

        return total_methods / len(classes)

    def _find_all_classes(self, node):
        """Find all class nodes"""
        classes = []
        if node.type in ['class_specifier', 'struct_specifier']:
            classes.append(node)
        for child in node.children:
            classes.extend(self._find_all_classes(child))
        return classes

    def _count_inheritance(self, root):
        """Count classes that use inheritance"""
        classes = self._find_all_classes(root)
        inheritance_count = 0

        for cls in classes:
            # Look for base_class_clause
            for child in cls.children:
                if child.type == 'base_class_clause':
                    inheritance_count += 1
                    break

        return inheritance_count

    def _custom_features(self):
        """S11, S12, S14, S19, S20"""

        # S11: Code duplication (simplified token-based)
        duplication_score = self._calculate_duplication()

        # FIX S12: Variable name length using AST
        avg_var_length = self._calculate_avg_variable_length_fixed()

        # S14: Error handling count
        error_handling = self._count_error_handling()

        # FIX S19: Encapsulation score (public/private ratio)
        encapsulation = self._calculate_encapsulation()

        # FIX S20: Cohesion score using TCC
        cohesion = self._calculate_cohesion()

        return {
            'S11_code_duplication': duplication_score,
            'S12_variable_name_length_avg': avg_var_length,
            'S14_error_handling_count': error_handling,
            'S19_encapsulation_score': encapsulation,
            'S20_cohesion_score': cohesion,
        }

    def _calculate_duplication(self):
        """
        S11 — AST-based duplication detection.
        Detects structurally similar blocks (functions, loops, ifs, switches, try/catch).
        Returns ratio: duplicated_blocks / total_blocks
        """

        MIN_BLOCK_NODES = 7

        blocks = self._extract_duplication_blocks(self.tree.root_node, MIN_BLOCK_NODES)

        if not blocks:
            return 0.0

        from collections import Counter

        counts = Counter(blocks)

        duplicated = sum(count for sig, count in counts.items() if count > 1)

        return duplicated / len(blocks)

    def _extract_duplication_blocks(self, root, min_nodes):
        """
        Collect meaningful AST blocks for duplication detection.
        """

        CONTROL_NODES = {
            "function_definition",
            "for_statement",
            "while_statement",
            "do_statement",
            "if_statement",
            "switch_statement",
            "try_statement",
            "catch_clause",
        }

        blocks = []

        def node_size(node):
            """Count nodes in subtree"""
            count = 1
            for child in node.children:
                count += node_size(child)
            return count

        def normalize_node(node):
            """
            Normalize tree structure so logically similar
            code maps to same signature.
            """
            pieces = []

            def walk(n):
                t = n.type

                if t in ("identifier", "field_identifier"):
                    pieces.append("ID")
                elif t in ("string_literal", "char_literal"):
                    pieces.append("STR")
                elif t in ("number_literal", "preproc_number"):
                    pieces.append("NUM")
                else:
                    pieces.append(t)

                for c in n.children:
                    walk(c)

            walk(node)
            return " ".join(pieces)

        def walk(node):
            if node.type in CONTROL_NODES:
                if node_size(node) >= min_nodes:
                    signature = normalize_node(node)
                    blocks.append(signature)

            for c in node.children:
                walk(c)

        walk(root)
        return blocks

    def _calculate_avg_variable_length_fixed(self):
        """
        FIX S12: Calculate average variable name length using AST.
        Only counts actual variable declarations, not function/class names.
        """
        variables = []

        def extract_variable_name(node):
            """Extract variable name from a declarator node"""
            if node.type == 'identifier':
                return node.text.decode('utf8')

            # Recursively search for identifier in declarator
            for child in node.children:
                name = extract_variable_name(child)
                if name:
                    return name
            return None

        def find_variables(node):
            """Traverse AST to find variable declarations"""
            # Look for declarations
            if node.type == 'declaration':
                # Extract variable names from declarators
                for child in node.children:
                    if child.type in ['init_declarator', 'declarator']:
                        var_name = extract_variable_name(child)
                        if var_name:
                            variables.append(var_name)

            # Also check for parameter declarations
            elif node.type == 'parameter_declaration':
                for child in node.children:
                    if child.type == 'declarator':
                        var_name = extract_variable_name(child)
                        if var_name:
                            variables.append(var_name)

            # Recurse through children
            for child in node.children:
                find_variables(child)

        find_variables(self.tree.root_node)

        if not variables:
            return 0

        return sum(len(v) for v in variables) / len(variables)

    def _count_error_handling(self):
        """Count try blocks (each try+catch pair counted once) and NULL/error checks"""
        try_blocks = len(re.findall(r'\btry\s*\{', self.code))

        # Common error checks (NULL/nullptr guards, errno, error variables)
        error_checks = len(re.findall(r'if\s*\([^)]*(?:NULL|nullptr|errno|error)', self.code))

        return try_blocks + error_checks

    def _calculate_encapsulation(self):
        """
        Calculate encapsulation score by counting actual members.
        Returns ratio of private/protected members to total members.
        """
        classes = self._find_all_classes(self.tree.root_node)
        if not classes:
            return 0

        total_public = 0
        total_private = 0
        total_protected = 0

        for cls in classes:
            # Determine default access (class=private, struct=public)
            is_struct = cls.type == 'struct_specifier'
            current_access = 'public' if is_struct else 'private'

            # Find class body
            for child in cls.children:
                if child.type == 'field_declaration_list':
                    # Traverse class members
                    for member in child.children:
                        # Track access level changes
                        if member.type == 'access_specifier':
                            access_text = member.text.decode('utf8').strip()
                            if 'public' in access_text:
                                current_access = 'public'
                            elif 'private' in access_text:
                                current_access = 'private'
                            elif 'protected' in access_text:
                                current_access = 'protected'

                        # Count field declarations (member variables)
                        elif member.type == 'field_declaration':
                            var_count = self._count_declarators(member)
                            if current_access == 'public':
                                total_public += var_count
                            elif current_access == 'private':
                                total_private += var_count
                            elif current_access == 'protected':
                                total_protected += var_count

                        # Count function definitions (methods)
                        elif member.type == 'function_definition':
                            if current_access == 'public':
                                total_public += 1
                            elif current_access == 'private':
                                total_private += 1
                            elif current_access == 'protected':
                                total_protected += 1

        total = total_public + total_private + total_protected
        if total == 0:
            return 0

        return (total_private + total_protected) / total

    def _count_declarators(self, declaration_node):
        """Count number of variables in a declaration (e.g., int a,b,c = 3)"""
        count = 0

        def find_declarators(node):
            nonlocal count
            if node.type in ['field_declarator', 'init_declarator']:
                count += 1
            for child in node.children:
                find_declarators(child)

        find_declarators(declaration_node)
        return max(count, 1)  # At least 1 if no declarators found

    def _extract_class_variables(self, class_node):
        """Extract instance variable names from a class"""
        variables = set()

        for child in class_node.children:
            if child.type == 'field_declaration_list':
                for member in child.children:
                    if member.type == 'field_declaration':
                        # Extract variable names
                        var_names = self._extract_variable_names_from_node(member)
                        variables.update(var_names)

        return variables

    def _extract_variable_names_from_node(self, node):
        """Extract variable names from a field declaration node"""
        names = set()

        def traverse(n):
            if n.type in ['field_identifier', 'identifier']:
                # Check if it's not a type name
                parent = n.parent
                if parent and parent.type not in ['type_identifier', 'primitive_type']:
                    names.add(n.text.decode('utf8'))

            for child in n.children:
                traverse(child)

        traverse(node)
        return names

    def _extract_class_methods(self, class_node):
        """Extract method nodes from a class, including out-of-class definitions"""
        methods = []

        for child in class_node.children:
            if child.type == 'field_declaration_list':
                for member in child.children:
                    if member.type == 'function_definition':
                        methods.append(member)

        class_name = self._get_class_name(class_node)
        if class_name:
            methods.extend(self._find_out_of_class_methods(self.tree.root_node, class_name))

        return methods

    def _calculate_cohesion(self):
        """
        Calculate TCC (Tight Class Cohesion): Ratio of connected method pairs.
        Two methods are connected if they both access the same instance variable.
        """
        classes = self._find_all_classes(self.tree.root_node)
        if not classes:
            return 0

        class_scores = []

        for cls in classes:
            instance_vars = self._extract_class_variables(cls)
            methods = self._extract_class_methods(cls)

            if len(methods) < 2 or not instance_vars:
                continue

            # Build a list of which variables each method uses
            method_var_usage = []
            for method in methods:
                used_vars = set()

                def find_usage(node):
                    if node.type == 'identifier':
                        var_name = node.text.decode('utf8')
                        if var_name in instance_vars:
                            used_vars.add(var_name)
                    for child in node.children:
                        find_usage(child)

                find_usage(method)
                method_var_usage.append(used_vars)

            # Count connected pairs (methods that share at least one variable)
            connected_pairs = 0
            total_pairs = 0

            for i in range(len(methods)):
                for j in range(i + 1, len(methods)):
                    total_pairs += 1
                    # Check if methods i and j share any variables
                    shared = method_var_usage[i] & method_var_usage[j]
                    if shared:
                        connected_pairs += 1

            # Calculate TCC
            if total_pairs > 0:
                tcc = connected_pairs / total_pairs
                class_scores.append(tcc)

        if not class_scores:
            return 0

        return sum(class_scores) / len(class_scores)

    def analyze(self):
        """Extract all static features"""
        features = {}

        # Group 1: Lizard features (FAST)
        features.update(self._lizard_features())

        # Group 2: Simple regex features (FAST)
        features.update(self._regex_features())

        # Group 3: Tree-sitter AST features (MEDIUM)
        features.update(self._ast_features())

        # Group 4: Custom analysis (SLOWER)
        features.update(self._custom_features())

        return features


if __name__ == '__main__':
    obj = StaticAnalyzer('project-codenet-c++/s002859360.cpp')
    result = obj.analyze()

    print("=" * 60)
    print("STATIC ANALYSIS RESULTS")
    print("=" * 60)
    for key, value in result.items():
        print(f'{key}: {value}')



