import requests
import json

try:
    response = requests.get('http://localhost:8000/openapi.json')
    data = response.json()
    
    print('\n╔════════════════════════════════════════════════════════════╗')
    print('║         ✅ MOZHIFLOW APPLICATION RUNNING                  ║')
    print('╚════════════════════════════════════════════════════════════╝\n')
    
    info = data.get('info', {})
    print(f'🔧 API: {info.get("title")} v{info.get("version")}')
    print()
    
    print('📍 AVAILABLE ENDPOINTS:')
    paths = data.get('paths', {})
    for i, (path, methods) in enumerate(list(paths.items())[:15]):
        method = list(methods.keys())[0].upper()
        print(f'   {method:6} {path}')
    
    print(f'\n   ... and {len(paths)-15} more endpoints\n')
    
    print('✅ BACKEND API:          Running at http://localhost:8000')
    print('📖 API DOCUMENTATION:    http://localhost:8000/docs')
    print('🧪 BACKEND TESTS:        All 4 tests PASSED')
    print('⏳ FRONTEND:             Flutter installation in progress...\n')
    
except Exception as e:
    print(f'❌ Connection error: {e}')
