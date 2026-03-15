"""
Test script to verify the RAG Document Assistant setup.
Run this script to check if all dependencies are installed correctly.
"""

import sys
import importlib

def test_imports():
    """Test if all required packages can be imported."""
    required_packages = [
        'streamlit',
        'langchain',
        'openai',
        'PyPDF2',
        'faiss',
        'dotenv',
        'tiktoken'
    ]
    
    print("🔍 Testing package imports...")
    print("-" * 40)
    
    all_success = True
    
    for package in required_packages:
        try:
            if package == 'PyPDF2':
                importlib.import_module('PyPDF2')
            elif package == 'faiss':
                importlib.import_module('faiss')
            elif package == 'dotenv':
                importlib.import_module('dotenv')
            else:
                importlib.import_module(package)
            
            print(f"✅ {package}: OK")
        except ImportError as e:
            print(f"❌ {package}: FAILED - {e}")
            all_success = False
    
    print("-" * 40)
    
    if all_success:
        print("🎉 All packages imported successfully!")
        return True
    else:
        print("❌ Some packages failed to import. Please run: pip install -r requirements.txt")
        return False

def test_modules():
    """Test if our custom modules can be imported."""
    print("\n🔍 Testing custom modules...")
    print("-" * 40)
    
    modules = ['document_processor', 'rag_system']
    all_success = True
    
    for module in modules:
        try:
            importlib.import_module(module)
            print(f"✅ {module}.py: OK")
        except ImportError as e:
            print(f"❌ {module}.py: FAILED - {e}")
            all_success = False
    
    print("-" * 40)
    
    if all_success:
        print("🎉 All custom modules imported successfully!")
        return True
    else:
        print("❌ Some custom modules failed to import.")
        return False

def test_basic_functionality():
    """Test basic functionality without API calls."""
    print("\n🔍 Testing basic functionality...")
    print("-" * 40)
    
    try:
        from document_processor import DocumentProcessor
        from langchain.schema import Document
        
        # Create a document processor instance
        processor = DocumentProcessor()
        print("✅ DocumentProcessor created successfully")
        
        # Test text chunking with sample text
        sample_text = "This is a test document. " * 100  # Create longer text
        documents = processor.chunk_text(sample_text, "test_source")
        
        if documents and len(documents) > 0:
            print(f"✅ Text chunking works (created {len(documents)} chunks)")
        else:
            print("❌ Text chunking failed")
            return False
        
        # Test document stats
        stats = processor.get_document_stats(documents)
        if stats and 'total_chunks' in stats:
            print(f"✅ Document stats generated (total chunks: {stats['total_chunks']})")
        else:
            print("❌ Document stats failed")
            return False
        
        print("-" * 40)
        print("🎉 Basic functionality test passed!")
        return True
        
    except Exception as e:
        print(f"❌ Basic functionality test failed: {e}")
        return False

def main():
    """Run all tests."""
    print("🧪 RAG Document Assistant - Setup Test")
    print("=" * 50)
    
    # Test 1: Package imports
    imports_ok = test_imports()
    
    # Test 2: Custom modules
    modules_ok = test_modules()
    
    # Test 3: Basic functionality (only if imports work)
    functionality_ok = False
    if imports_ok and modules_ok:
        functionality_ok = test_basic_functionality()
    
    # Final results
    print("\n" + "=" * 50)
    print("📊 TEST RESULTS SUMMARY")
    print("=" * 50)
    print(f"Package imports: {'✅ PASS' if imports_ok else '❌ FAIL'}")
    print(f"Custom modules: {'✅ PASS' if modules_ok else '❌ FAIL'}")
    print(f"Basic functionality: {'✅ PASS' if functionality_ok else '❌ FAIL'}")
    
    if imports_ok and modules_ok and functionality_ok:
        print("\n🎉 ALL TESTS PASSED!")
        print("Your RAG Document Assistant is ready to use!")
        print("Run 'streamlit run app.py' to start the application.")
    else:
        print("\n❌ SOME TESTS FAILED!")
        print("Please fix the issues above before running the application.")
        if not imports_ok:
            print("- Install missing packages: pip install -r requirements.txt")
        if not modules_ok:
            print("- Check that all Python files are in the same directory")
    
    return imports_ok and modules_ok and functionality_ok

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)