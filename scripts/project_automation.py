"""
Project automation and setup scripts
"""
import os
import sys
from pathlib import Path
import subprocess

def setup_environment():
    """Setup virtual environment and install dependencies"""
    print("🔧 Setting up development environment...")
    
    # Create virtual environment
    subprocess.run([sys.executable, "-m", "venv", "venv"])
    
    # Install requirements
    if os.name == 'nt':  # Windows
        pip_path = "venv\\Scripts\\pip"
    else:  # Unix/MacOS
        pip_path = "venv/bin/pip"
    
    subprocess.run([pip_path, "install", "-r", "requirements.txt"])
    print("✅ Environment setup complete!")

def create_project_template(project_name: str, category: str):
    """Create a new project template"""
    project_path = Path(f"src/{category}/{project_name}")
    project_path.mkdir(parents=True, exist_ok=True)
    
    # Create standard files
    files_to_create = [
        "README.md",
        "data_analysis.ipynb", 
        "model_training.py",
        "evaluation.py"
    ]
    
    for file_name in files_to_create:
        (project_path / file_name).touch()
    
    print(f"✅ Created project template: {project_path}")

def run_all_tests():
    """Run tests across all projects"""
    print("🧪 Running comprehensive test suite...")
    
    # Find all Python test files
    test_files = list(Path(".").rglob("test_*.py"))
    
    for test_file in test_files:
        print(f"Running {test_file}...")
        subprocess.run([sys.executable, "-m", "pytest", str(test_file)])
    
    print("✅ All tests completed!")

def generate_project_report():
    """Generate comprehensive project report"""
    print("📊 Generating project portfolio report...")
    
    categories = ["healthcare", "finance", "real_estate", "smart_city", "business_intelligence", "specialized"]
    
    report = "# ML Projects Portfolio Report\n\n"
    
    for category in categories:
        category_path = Path(f"src/{category}")
        if category_path.exists():
            projects = [p.name for p in category_path.iterdir() if p.is_dir()]
            report += f"## {category.replace('_', ' ').title()}\n"
            report += f"Projects: {len(projects)}\n"
            for project in projects:
                report += f"- {project.replace('_', ' ').title()}\n"
            report += "\n"
    
    with open("PROJECT_REPORT.md", "w") as f:
        f.write(report)
    
    print("✅ Project report generated: PROJECT_REPORT.md")

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="ML Projects Portfolio Automation")
    parser.add_argument("--setup", action="store_true", help="Setup development environment")
    parser.add_argument("--create", nargs=2, metavar=("NAME", "CATEGORY"), help="Create new project template")
    parser.add_argument("--test", action="store_true", help="Run all tests")
    parser.add_argument("--report", action="store_true", help="Generate project report")
    
    args = parser.parse_args()
    
    if args.setup:
        setup_environment()
    elif args.create:
        create_project_template(args.create[0], args.create[1])
    elif args.test:
        run_all_tests()
    elif args.report:
        generate_project_report()
    else:
        print("Use --help for available options")